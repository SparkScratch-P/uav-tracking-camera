
#include "mission.h"

int main(void)
{
    mission_init();

    while (g_running)
    {
        if (mission_wait_frame())
        {
            if (target_visible())
                servo_lock();
            else
                servo_idle();
        }
    }

    mission_shutdown();
    return 0;
}
