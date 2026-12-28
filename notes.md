**Camera code → Hand tracking code → Cleanup code → Gesture model → Stabilizer → Controller → Drone code → Drone**

| Block | What it does | Takes in | Gives out |
|---|---|---|---|
| Camera code | Grabs webcam frames | Live video | One image |
| Hand tracking code | Runs MediaPipe | Image | 21 hand points |
| Cleanup code | Centres and scales the points | 21 points | 42 numbers |
| Gesture model | Runs your PyTorch MLP | 42 numbers | Gesture + confidence |
| Stabilizer | Waits for the gesture to hold | Recent guesses | One confirmed gesture |
| Controller | Checks the drone's state | Confirmed gesture | Allowed command |
| Drone code | Talks to the drone or mock | Command | Signal over Wi-Fi |

For example, you show an open palm. The model says "hover, 0.97" for several frames, the stabilizer confirms it, the controller sees the drone is flying, and the drone code tells it to stop and hold position.

Two side paths sit outside this live loop:

- **Training (done beforehand):** Camera → Hand tracking → Cleanup → Save to CSV → Train → Model file
- **Safety (always running):** No hand or an emergency key → Controller → Hover or land

Training and live use must share the same cleanup code. If they differ, the model will see unfamiliar numbers and guess badly.