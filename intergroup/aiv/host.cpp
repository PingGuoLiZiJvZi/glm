#include <cstdint>
#include "acl/acl.h"
#include "aclrtlaunch_glm_relay_copy_aiv.h"

extern "C" int relay_copy(void *stream, void *dst, const void *src, uint64_t bytes, uint32_t cores) {
    if (cores == 0 || cores > 40 || bytes % 32 != 0) return ACL_ERROR_INVALID_PARAM;
    if (bytes == 0) return ACL_SUCCESS;
    if (!dst || !src || (reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) % 32 != 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACLRT_LAUNCH_KERNEL(glm_relay_copy_aiv)(
        cores, stream, static_cast<uint8_t *>(dst), static_cast<uint8_t *>(const_cast<void *>(src)), bytes);
}

#include "aclrtlaunch_glm_relay_queue.h"
extern "C" int relay_queue(void *stream, uint8_t *src, uint8_t *dst, uint8_t *tx,
    uint8_t *rx, uint8_t *status, uint32_t bytes, uint32_t epoch, uint32_t mode, uint32_t cores) {
    if(!cores || cores>40 || bytes%32 || !bytes || bytes>536870912 || !epoch || epoch>65535 ||
       !mode || mode>3 || !status || ((mode&1) && (!src||!tx)) || ((mode&2) && (!dst||!rx)))
        return ACL_ERROR_INVALID_PARAM;
    return ACLRT_LAUNCH_KERNEL(glm_relay_queue)(cores,stream,src,dst,tx,rx,status,bytes,epoch<<16,mode);
}
