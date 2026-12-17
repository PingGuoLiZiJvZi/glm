"""A transfer counts its payload once. Leave warmup and unverified data out."""
import collections
import csv
import pathlib
import statistics
import sys

def report(path):
    groups=collections.defaultdict(list)
    for row in csv.reader(path.read_text().splitlines()):
        if not row or row[0] != 'SAMPLE' or row[-1] != 'OK':
            continue
        _,method,loc,name,pairs,direction,size,chunk,trial,count,elapsed,_,_=row
        if not int(trial):
            continue
        assert int(count)==int(size)*int(pairs)*(2 if direction=='2' else 1)
        key=(method,loc,name,pairs,['A>B','B>A','A+B'][int(direction)],size,chunk)
        groups[key].append((int(count)/int(elapsed),int(elapsed)/1000))
    print(path.name)
    for key,rows in groups.items():
        bw,us=zip(*rows)
        print(*key, 'n=%d med=%.3f min=%.3f max=%.3f GB/s %.2f us'%(
            len(rows),statistics.median(bw),min(bw),max(bw),statistics.median(us)))

for f in sys.argv[1:]:
    report(pathlib.Path(f))
