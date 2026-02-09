import mediapipe
print(f"MediaPipe Location: {mediapipe.__file__}")
print(f"Dir: {dir(mediapipe)}")
try:
    import mediapipe.python.solutions as solutions
    print("Direct import of solutions worked")
except ImportError as e:
    print(f"Direct import failed: {e}")

try: 
    print(f"mp.solutions: {mediapipe.solutions}")
except AttributeError:
    print("mediapipe.solutions not found")
