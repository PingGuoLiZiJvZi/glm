#include "acl/acl.h"
#include "aclrtlaunch_glm_mega.h"

extern "C" int glm_queue_words() { return 23; }

extern "C" int launch(void *stream, uint8_t *plan, uint8_t *queue, uint32_t rounds) {
    return ACLRT_LAUNCH_KERNEL(glm_mega)(20, stream, plan, queue, rounds);
}
