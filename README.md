# Puff-Patrol
This is a fun AI-powered program that uses your webcam to detect when you hit your vape and instantly warns you to put it down.

It uses MediaPipe to track your face and hands in real time, flags it when a hand lingers near your mouth for a beat too long, and responds with an on-screen flash, a random warning message, and a siren beep. It also keeps a running log of how many times it's caught you today, your all-time count, and your best "clean streak."


# Requirements
- Python 3.9–3.11 (MediaPipe support on 3.12+ is inconsistent depending on your OS — 3.11 is the safest bet)
- A webcam
- An internet connection the first time you run it, so it can download two small MediaPipe model files (a few MB total)