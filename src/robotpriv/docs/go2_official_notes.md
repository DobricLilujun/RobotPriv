# GO2 EDU Official Notes (checked: 2026-03-01)

## Official sources consulted

1. Unitree official SDK2 Python repository:
   - https://github.com/unitreerobotics/unitree_sdk2_python

2. SDK package metadata (`setup.py`, branch `master`):
   - `python_requires='>=3.8'`
   - https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/setup.py
   - README dependency statement is also `Python >= 3.8`:
   - https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/README.md

3. Official GO2 example scripts used for API mapping:
   - High-level sport control:
     https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/go2/high_level/go2_sport_client.py
   - Front camera stream:
     https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/go2/front_camera/camera_opencv.py
   - Obstacle-avoid movement:
     https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/obstacles_avoid/obstacles_avoid_move.py
   - Obstacle-avoid switch:
     https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/obstacles_avoid/obstacles_avoid_switch.py

4. Official GO2 SDK client classes used in this package:
   - Sport client:
     https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/unitree_sdk2py/go2/sport/sport_client.py
   - Video client:
     https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/unitree_sdk2py/go2/video/video_client.py
   - Obstacle avoid client:
     https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/unitree_sdk2py/go2/obstacles_avoid/obstacles_avoid_client.py

5. Unitree developer portal pages for GO2 EDU secondary development
   (linked from official SDK README and the provided portal URL):
   - Developer home:
     https://support.unitree.com/home/en/developer/
   - Quick start:
     https://support.unitree.com/home/en/developer/Quick_start
   - Sports services:
     https://support.unitree.com/home/en/developer/sports_services
   - Obstacles avoid client:
     https://support.unitree.com/home/en/developer/ObstaclesAvoidClient
   - VUI client:
     https://support.unitree.com/home/en/developer/VuiClient

6. SmolVLM official model pages:
   - https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct
   - https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF

7. llama.cpp server usage for Hugging Face download (`-hf`):
   - https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

## SDK Python version conclusion

For GO2 EDU development with official `unitree_sdk2_python`, the documented minimum
Python version is **3.8** (`python_requires='>=3.8'`).

## Practical compatibility note

This project targets GO2 EDU-style secondary development through SDK2 APIs.
Exact runtime compatibility still depends on your firmware, network setup, and the exact SDK commit installed on your robot-side control machine.

## Quick-start constraints extracted from official developer portal

From `Quick_start` and related pages on https://support.unitree.com/home/en/developer:

- Official development recommendation is Linux (Ubuntu 20.04/22.04).
- User PC must connect to GO2 over Ethernet and use subnet `192.168.123.x`.
- GO2 onboard computer default IP is `192.168.123.161`.
- User adapter IP must not collide with robot IP (`192.168.123.161`).
- Before running demos, verify reachability with `ping 192.168.123.161`.
- Use the exact network interface name associated with the `192.168.123.x` adapter in SDK initialization.

## Motion service interface version note

The `sports_services` page indicates some pages apply to software versions `< 1.1.6` and points newer firmware users to `Motion Services Interface V2.0`.
Current RobotPriv mappings remain based on SDK2 Python examples and should be validated against your exact GO2 firmware version.
