"""Check the device view before setting a context."""
import ctypes as c
import json
import os
from pathlib import Path


def check(err):
    if err:
        raise RuntimeError(f"ACL error {err}")


def mapping(acl, *, joint=False):
    expected = tuple(map(int, os.environ["GLM_PHYSICAL"].split()))
    allowed = ((1,3,5,7,8,9,10,11),) if joint else ((8,), (9,), (8,9,10,11))
    if expected not in allowed:
        raise RuntimeError(f"unexpected device assignment {expected}")
    count, physical = c.c_uint32(), c.c_int32()
    check(acl.aclrtGetDeviceCount(c.byref(count)))
    actual = []
    for i in range(count.value):
        check(acl.aclrtGetPhyDevIdByUserDevId(i, c.byref(physical)))
        actual.append(physical.value)
    if tuple(actual) != expected:
        raise RuntimeError(f"container exposes {actual}, expected {expected}")
    return actual


def available(acl):
    free, total = c.c_size_t(), c.c_size_t()
    check(acl.aclrtGetMemInfo(1, c.byref(free), c.byref(total)))
    return free.value, total.value


def probe():
    acl = c.CDLL("libascendcl.so")
    check(acl.aclInit(None))
    try:
        result = []
        for rank, physical in enumerate(mapping(acl)):
            check(acl.aclrtSetDevice(rank))
            try:
                free, total = available(acl)
                result.append(dict(rank=rank, physical=physical, free=free, total=total))
            finally:
                check(acl.aclrtResetDevice(rank))
        return result
    finally:
        check(acl.aclFinalize())


if __name__ == "__main__":
    print(json.dumps(probe()))
