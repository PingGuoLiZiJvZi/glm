// Cross-root host relay only. No peer mapping or inter-device copy.
#include <acl/acl.h>
#include <sys/mman.h>
#include <dlfcn.h>
#include <unistd.h>
#include <sched.h>
#include <pthread.h>
#include <chrono>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
using namespace std;
using Byte = unsigned char;
using U = uint64_t;
constexpr U MiB=1UL<<20;
constexpr int DEPTH=8;
[[noreturn]] void fail(const char* what, int code=-1) {
    fprintf(stderr,"ERROR %s (%d)\n",what,code);
    fflush(nullptr);
    _Exit(1);
}
#define ACL(f) do { int ret_ = (f); if (ret_ != ACL_SUCCESS) fail(#f,ret_); } while(0)
static U ns() {
    return chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now().time_since_epoch()).count();
}
void pin(int cpu) {
    cpu_set_t s;
    CPU_ZERO(&s); CPU_SET(cpu,&s);
    if(pthread_setaffinity_np(pthread_self(),sizeof s,&s)) fail("cpu affinity");
}
struct Device {
    int phys, logical, cpu;
    aclrtContext ctx;
    void use() const { ACL(aclrtSetCurrentContext(ctx)); }
};
vector<Device> devs;
using AIV = int(*)(void*,void*,const void*,U,uint32_t);
AIV copy_aiv=nullptr;
using Queue = int(*)(void*,Byte*,Byte*,Byte*,Byte*,Byte*,uint32_t,uint32_t,uint32_t,uint32_t);
Queue queue_op=nullptr;
bool autonomous=false;
#include <sys/socket.h>
#include <sys/un.h>
#include <poll.h>
#include <array>
#include <new>

int side;
int lanes;
unsigned cores=40;
int fd;
constexpr U ctrlSize=2*MiB, maxSpan=128*MiB;
struct alignas(128) Stamp { atomic<U> x{0}; };
struct Flow {
    Stamp posted[DEPTH], done[DEPTH];
    Stamp ready[2], prepared[2], start[2], end[2], checked;
};
struct Control {
    Stamp barrier[2];
    Stamp failed;
    Flow flow[4];
};
static_assert(atomic<U>::is_always_lock_free);
Control* ctl;
static void init() {
    ACL(aclInit(nullptr));
    uint32_t count=0;
    ACL(aclrtGetDeviceCount(&count));
    for(int l=0;l<lanes;++l) {
        int wanted=side ? 10+l : 3+2*l;
        for(unsigned i=0;i<count;++i) {
            int32_t p=-1;
            ACL(aclrtGetPhyDevIdByUserDevId(i,&p));
            if(p==wanted) devs.push_back({p,int(i),(side?48:0)+6*l,nullptr});
        }
    }
    if(int(devs.size())!=lanes) fail("physical ID check");
    for(auto &d:devs) {
        pin(d.cpu+10);
        ACL(aclrtSetDevice(d.logical));
        ACL(aclrtGetCurrentContext(&d.ctx));
        ACL(aclrtSetOpExecuteTimeOut(3));
        aclrtHostMemMapCapability cap{};
        auto rc=aclrtHostMemMapCapabilities(d.logical,ACL_RT_HAC_TYPE_AIV,&cap);
        printf("physical=%d logical=%d host_aiv=%d query_rc=%d\n",d.phys,d.logical,int(cap),rc);
    }
    auto lib=dlopen("./librelay_aiv.so",RTLD_NOW|RTLD_LOCAL);
    if(!lib) fail(dlerror());
    copy_aiv=(AIV)dlsym(lib,"relay_copy");
    queue_op=(Queue)dlsym(lib,"relay_queue");
    if(!copy_aiv || !queue_op) fail(dlerror());
}
// Two isolated ACL processes exchange only a descriptor for shared CPU memory.
void join_group(const char *name) {
    int s=socket(AF_UNIX,SOCK_SEQPACKET,0);
    sockaddr_un a{}; a.sun_family=AF_UNIX;
    if(strlen(name)>=sizeof(a.sun_path)-1) fail("name");
    memcpy(a.sun_path+1,name,strlen(name));
    int n=offsetof(sockaddr_un,sun_path)+1+strlen(name);
    char byte=0;
    iovec v{&byte,1};
    alignas(cmsghdr) char ctrl[CMSG_SPACE(sizeof(int))]{};
    msghdr msg{}; msg.msg_iov=&v; msg.msg_iovlen=1;
    msg.msg_control=ctrl; msg.msg_controllen=sizeof ctrl;
    if(side==1) {
        if(bind(s,(sockaddr*)&a,n)||listen(s,1)) fail("listen",errno);
        pollfd p{s,POLLIN,0};
        if(poll(&p,1,18000)!=1) fail("waiting for local partner");
        int peer=accept(s,nullptr,nullptr);
        fd=memfd_create("glm-bw",MFD_CLOEXEC);
        if(fd<0 || ftruncate(fd,ctrlSize+4*maxSpan)) fail("shared memory");
        void* base=mmap(nullptr,ctrlSize,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
        if(base==MAP_FAILED) fail("control mapping");
        ctl=new(base) Control{};
        cmsghdr *c=CMSG_FIRSTHDR(&msg);
        c->cmsg_level=SOL_SOCKET; c->cmsg_type=SCM_RIGHTS; c->cmsg_len=CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(c),&fd,sizeof(int));
        if(sendmsg(peer,&msg,0)!=1) fail("send");
        close(peer);
    } else {
        U until=ns()+18000000000ULL;
        while(connect(s,(sockaddr*)&a,n)) {
            if(ns()>until) fail("connect",errno);
            usleep(10000);
        }
        if(recvmsg(s,&msg,0)!=1) fail("recv");
        cmsghdr* c=CMSG_FIRSTHDR(&msg);
        if(!c || c->cmsg_type!=SCM_RIGHTS) fail("missing shared fd");
        memcpy(&fd,CMSG_DATA(c),sizeof(int));
        void* base=mmap(nullptr,ctrlSize,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
        if(base==MAP_FAILED) fail("control mapping");
        ctl=(Control*)base;
    }
    close(s);
}
void wait_for(Stamp& s,U value) {
    U until=ns()+12000000000ULL;
    while(s.x.load(memory_order_acquire)<value) {
        if(ns()>until) fail("partner timeout");
        usleep(100);
    }
}
void barrier() {
    static U seq=0;
    ctl->barrier[side].x.store(++seq,memory_order_release);
    wait_for(ctl->barrier[1-side],seq);
}
struct Config {
    string label;
    int pairs, direction; // 0 forward, 1 reverse, 2 both
    U payload, chunk;
    int samples;
};
struct Port {
    int index;
    bool sending;
    Device d;
    Flow& f;
    bool aiv;
    U capacity, span;
    Byte *host=nullptr,*mapped=nullptr,*device=nullptr,*scratch=nullptr;
    aclrtEvent events[DEPTH]{};
    aclrtStream stream=nullptr;
    bool registered=false;
    int cpu;
    Byte* status=nullptr;
    Port(int idx,bool use_aiv,U cap,U bytes):index(idx),sending(idx%2==side),d(devs[idx/2]),
        f(ctl->flow[idx]),aiv(use_aiv),capacity(cap),span(bytes),cpu(d.cpu+2+idx%2) {
        pin(cpu); d.use();
        void *p=mmap(nullptr,span,PROT_READ|PROT_WRITE,MAP_SHARED,fd,ctrlSize+index*maxSpan);
        if(p==MAP_FAILED) fail("map host",errno);
        host=(Byte*)p;
        ACL(aclrtMalloc((void**)&device,capacity,ACL_MEM_MALLOC_HUGE_FIRST));
        ACL(aclrtMallocHost((void**)&scratch,min(capacity,16*MiB)));
        ACL(aclrtCreateStream(&stream));
        ACL(aclrtMalloc((void**)&status,40*32,ACL_MEM_MALLOC_HUGE_FIRST));
        for(auto& e:events) ACL(aclrtCreateEvent(&e));
    }
    int attach() {
        d.use();
        ifstream maps("/proc/self/numa_maps");
        for(string line;getline(maps,line);) {
            if(strtoull(line.c_str(),nullptr,16)==(uintptr_t)host && line.find(" N")!=string::npos)
                printf("placement phys=%d flow=%d %s\n",d.phys,index,line.substr(line.find(" N")).c_str());
        }
        int rc=aclrtHostRegisterV2(host,span,aiv ? ACL_HOST_REG_MAPPED : ACL_HOST_REG_PINNED);
        if(rc) return rc;
        registered=true;
        return aiv ? aclrtHostGetDevicePointer(host,(void**)&mapped,0) : 0;
    }
    ~Port() {
        d.use();
        for(auto& e:events) ACL(aclrtDestroyEvent(e));
        ACL(aclrtDestroyStream(stream));
        if(registered) ACL(aclrtHostUnregister(host));
        ACL(aclrtFreeHost(scratch)); ACL(aclrtFree(device)); ACL(aclrtFree(status));
        munmap(host,span);
    }
    // Every byte checked for each generation, each lane and each direction.
    void pattern(U n,U gen) {
        const U salt=(gen*0x9e3779b97f4a7c15ULL)^((index+1)*0x55aa3c1f9823865bULL);
        for(U pos=0;pos<n;pos+=16*MiB) {
            U len=min(16*MiB,n-pos);
            U *p=(U*)scratch;
            if(!sending) ACL(aclrtMemcpy(scratch,len,device+pos,len,ACL_MEMCPY_DEVICE_TO_HOST));
            U errors=0;
            if(sending) {
                for(U j=0;j<len/8;++j) p[j]=salt^((pos/8+j)*0xc6a4a7935bd1e995ULL);
                ACL(aclrtMemcpy(device+pos,len,scratch,len,ACL_MEMCPY_HOST_TO_DEVICE));
            } else {
                for(U j=0;j<len/8;++j) errors |= p[j]^(salt^((pos/8+j)*0xc6a4a7935bd1e995ULL));
                if(errors) {
                    fprintf(stderr,"payload mismatch generation=%lu lane=%d at offset %lu\n",gen,index,pos);
                    fail("verification");
                }
            }
        }
    }
    void transfer(U n,U chunk) {
        const U blocks=(n+chunk-1)/chunk;
        U next=0,head=0,deadline=ns()+5000000000ULL;
        while(head<blocks) {
            while(next<blocks && next-head<DEPTH/2) {
                U j=next%DEPTH;
                if(sending && next>=DEPTH && f.done[j].x.load(memory_order_acquire)<next-DEPTH+1) break;
                if(!sending && f.posted[j].x.load(memory_order_acquire)<next+1) break;
                U off=next*chunk,len=min(chunk,n-off);
                Byte* v=device+off;
                Byte* h=(aiv?mapped:host)+j*chunk;
                if(aiv) {
                    ACL(copy_aiv(stream,sending?h:v,sending?v:h,len,cores));
                } else {
                    ACL(aclrtMemcpyAsync(sending?h:v,len,sending?v:h,len,
                        sending?ACL_MEMCPY_DEVICE_TO_HOST:ACL_MEMCPY_HOST_TO_DEVICE,stream));
                }
                ACL(aclrtRecordEvent(events[j],stream));
                ++next;
            }
            if(head==next) {
                if(ns()>deadline) fail("data transfer timeout");
                continue;
            }
            U j=head%DEPTH;
            ACL(aclrtSynchronizeEventWithTimeout(events[j],5000));
            (sending?f.posted[j]:f.done[j]).x.store(head+1,memory_order_release);
            ++head;
        }
        ACL(aclrtSynchronizeStreamWithTimeout(stream,5000));
    }
    void run(const Config& cfg,U gen,pthread_barrier_t* gate,Port* opposite) {
        pin(cpu); d.use();
        U n=(cfg.payload+31)/32*32;
        if(n>capacity || cfg.chunk*DEPTH>span || cfg.chunk%32) fail("test shape");
        if(sending) {
            for(int j=0;j<DEPTH;++j) {
                f.posted[j].x.store(0); f.done[j].x.store(0);
            }
            pattern(n,gen);
        } else ACL(aclrtMemset(device,n,0xa6,n));
        pthread_barrier_wait(gate);
        f.prepared[side].x.store(gen,memory_order_release);
        // Wait for a common start after both processes have initialized the payload.
        pthread_barrier_wait(gate);
        bool dual=cfg.direction==2;
        bool launch=autonomous && (!dual || sending);
        f.start[side].x.store(ns());
        if(launch) {
            Port *tx=sending ? this : opposite;
            Port *rx=sending ? opposite : this;
            ACL(queue_op(stream,tx->device,rx->device,tx->mapped,rx->mapped,
                         status,n,gen,dual?3:sending?1:2,cores));
            ACL(aclrtSynchronizeStreamWithTimeout(stream,5000));
        } else if (!autonomous) transfer(n,cfg.chunk);
        f.end[side].x.store(ns());
        pthread_barrier_wait(gate);
        pthread_barrier_wait(gate);
        if(launch) {
            uint32_t stamps[40*8];
            ACL(aclrtMemcpy(stamps,sizeof stamps,status,sizeof stamps,ACL_MEMCPY_DEVICE_TO_HOST));
            for(unsigned i=0; i<cores*8; ++i)
                if(stamps[i]!=(gen<<16)) fail("device transfer status",int(stamps[i]));
        }
        if(!sending) {
            pattern(n,gen);
            f.checked.x.store(gen,memory_order_release);
        }
    }
};
void timed_barrier() {
    static U seq=0;
    ctl->flow[0].ready[side].x.store(++seq,memory_order_release);
    U until=ns()+8000000000ULL;
    while(ctl->flow[0].ready[1-side].x.load(memory_order_acquire)<seq) {
        if(ns()>until) fail("window timeout");
    }
}
void sample(const Config& c,vector<unique_ptr<Port>>& ports,const string& engine,const string& loc) {
    static U gen=0;
    vector<Port*> used;
    for(auto& p:ports)
        if(p->index/2<c.pairs && (c.direction==2 || p->index%2==c.direction)) used.push_back(p.get());
    if(used.empty()) fail("no active pairs");
    for(int trial=0;trial<=c.samples;trial++) {
        ++gen;
        pthread_barrier_t gate;
        pthread_barrier_init(&gate,nullptr,used.size()+1);
        vector<thread> threads;
        for(auto p:used) threads.emplace_back([&,p]{p->run(c,gen,&gate,ports[p->index^1].get());});
        pthread_barrier_wait(&gate);
        timed_barrier();
        pthread_barrier_wait(&gate);
        pthread_barrier_wait(&gate);
        barrier();
        pthread_barrier_wait(&gate);
        for(auto& t:threads) t.join();
        pthread_barrier_destroy(&gate);
        barrier();
        if(side==0) {
            U begin=~U(0),end=0;
            for(auto p:used) {
                if(p->f.checked.x.load()!=gen) fail("unchecked window");
                for(int j=0;j<2;j++) {
                    begin=min(begin,p->f.start[j].x.load());
                    end=max(end,p->f.end[j].x.load());
                }
            }
            if(end<=begin) fail("timer");
            printf("SAMPLE,%s,%s,%s,%d,%d,%lu,%lu,%d,%lu,%lu,%.5f,OK\n",engine.c_str(),loc.c_str(),
                c.label.c_str(),c.pairs,c.direction,c.payload,c.chunk,trial,c.payload*used.size(),end-begin,
                double(c.payload*used.size())/double(end-begin));
        }
        barrier();
    }
}
int main(int argc,char** argv) {
    if(argc<6) return 2;
    setbuf(stdout,nullptr);
    side=atoi(argv[1]);
    const bool pilot=string(argv[3])=="pilot";
    lanes=pilot?1:2;
    const string engine=argv[4],loc=argv[5];
    autonomous=engine=="queue";
    bool aiv=autonomous || engine=="aiv";
    if(!aiv && engine!="dma") fail("engine");
    init();
    join_group(argv[2]);
    U cap=(pilot?32:512)*MiB;
    U span=(pilot?8:64)*MiB;
    vector<unique_ptr<Port>> ports;
    for(int i=0;i<2*lanes;++i) {
        auto p=make_unique<Port>(i,aiv,cap,span);
        int home=loc=="src" ? i%2 : loc=="dst" ? 1-i%2 : loc=="stripes" ? i/2 : stoi(loc);
        if(side==home) memset(p->host,0x5a,span);
        ports.emplace_back(move(p));
    }
    barrier();
    for(auto& p:ports) {
        int rc=p->attach();
        if(rc) {
            fprintf(stderr,"registration failed mode=%s side=%d rc=%d\n",engine.c_str(),side,rc);
            ctl->failed.x.store(1); break;
        }
    }
    barrier();
    bool ok=!ctl->failed.x.load();
    pin((side?48:0)+18);
    if(ok) {
        vector<Config> cases;
        cases.push_back({"small",lanes,2,41040,41056,pilot?3:0});
        if(pilot) cases.push_back({"check",1,2,32*MiB,MiB,2});
        else {
            for(int i=6; i<argc;++i) {
                string s=argv[i]; replace(s.begin(),s.end(),':',' ');
                Config c; istringstream q(s);
                if(!(q>>c.label>>c.pairs>>c.direction>>c.payload>>c.chunk>>c.samples)) fail("invalid config");
                cases.push_back(c);
            }
        }
        for(auto& c: cases) {
            auto sep=c.label.find('-');
            cores=40;
            if(sep!=string::npos && sep+1<c.label.size() && c.label.find_first_not_of("0123456789",sep+1)==string::npos)
                cores=stoul(c.label.substr(sep+1));
            if(cores<1 || cores>40 || c.pairs<1 || c.pairs>lanes || c.direction<0 || c.direction>2 || !c.payload || c.payload>cap || !c.chunk || c.chunk>span/DEPTH) fail("invalid size");
            if(autonomous) c.chunk=32768;
            sample(c,ports,engine,loc);
        }
    }
    barrier();
    ports.clear();
    barrier();
    munmap(ctl,ctrlSize); close(fd);
    ACL(aclFinalize());
    return ok ? 0 : 1;
}
