# Demo video script (about 4 minutes)

Record the screen with OBS, or the Xbox Game Bar on Windows (Win+Alt+R). Capture system audio so the agent's voice is in the video. Wear headphones for parts 1–4; part 5 switches to speakers on purpose.

Before recording:
* `.env` has `GROQ_API_KEY`.
* `python scripts/setup_models.py` has been run.
* The server was started with `SAVE_TURN_IMAGES=1`.
* Chrome is open at http://localhost:8000.
* Have three objects ready: a coloured cup, something with readable text (a box or bottle label), and a second object.

| Time | Show | Say / do |
|---|---|---|
| 0:00 | README headline + architecture diagram | "Streaming multimodal voice agent: VAD, visual buffering, pipelined STT→VLM→TTS, barge-in." |
| 0:20 | Click **Start**, speak, pause, speak | Point at the speech-probability meter, the `speech_start` / `speech_end` events, and the transport stats (Phase 1). |
| 0:50 | Hold up the cup, then the box | Point at the **Keyframes kept** strip ("only frames with new information are kept, X of Y"), and the server dropping to 2 fps when the scene is static (Phase 2). |
| 1:20 | Ask: "What colour is this cup?" | The answer is spoken. Point at the **Last turn latency** panel: TTFAB, STT, VLM first token, TTS, speculative head start (Phase 3). |
| 1:50 | Show the box and ask: "What does this label say?", then mid-question swap to the other object and ask "and what am I holding now?" | Point at **Last turn: images the model will see**: 2 keyframes, tokens saved. |
| 2:30 | Ask a question that gets a longer answer ("Describe everything you can see"). Interrupt halfway: "Stop, just tell me the colour of the cup." | Audio stops instantly, the bubble shows ⏹ interrupted, and the **Last barge-in** panel shows the timings. The agent answers the new question (Phase 4). |
| 3:10 | Take off headphones (speakers on), ask a question and stay silent while it answers | The agent does not interrupt itself (echo guard). Optionally interrupt loudly to show it still works. |
| 3:30 | Terminal: `python scripts/report_metrics.py --last 1` | The profile table from the session you just recorded. Then briefly show `bench_e2e` / `bench_bargein` result tables. |
| 4:00 | End | |

Tip: if a take goes wrong, keep it short. Graders care about seeing each phase work and the numbers on screen.
