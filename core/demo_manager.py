import json
import math

class DemoManager:
    """
    Manages the 'Puppeteer' Demo Logic.
    Loads a JSON script of gaze keyframes and interpolates
    gaze coordinates for any given video timestamp.
    """
    def __init__(self, script_path: str):
        self.keyframes = []
        self._load_script(script_path)
        
    def _load_script(self, path: str):
        try:
            with open(path, 'r') as f:
                data = json.load(f)
                
            # Convert "MM:SS" keys to Seconds (float)
            for time_str, coords in data.items():
                parts = time_str.split(':')
                seconds = int(parts[0]) * 60 + int(parts[1])
                self.keyframes.append({
                    'time': float(seconds),
                    'x': coords['x'],
                    'y': coords['y']
                })
            
            # Sort by time
            self.keyframes.sort(key=lambda k: k['time'])
            print(f"[VORR-LOG]: Loaded {len(self.keyframes)} demo keyframes.")
            
        except Exception as e:
            print(f"[VORR-LOG]: Error loading demo script: {e}")
            self.keyframes = []

    def get_gaze(self, current_time: float):
        """
        Get interpolated (X, Y) for the current timestamp.
        Returns None if before start or after end.
        """
        if not self.keyframes:
            return None
            
        # 1. Before first keyframe
        if current_time <= self.keyframes[0]['time']:
            k = self.keyframes[0]
            return (int(k['x']), int(k['y']))
            
        # 2. After last keyframe
        if current_time >= self.keyframes[-1]['time']:
            k = self.keyframes[-1]
            return (int(k['x']), int(k['y']))
            
        # 3. Interpolate between keyframes
        for i in range(len(self.keyframes) - 1):
            k1 = self.keyframes[i]
            k2 = self.keyframes[i+1]
            
            if k1['time'] <= current_time <= k2['time']:
                # Calculate ratio (0.0 to 1.0)
                duration = k2['time'] - k1['time']
                if duration == 0: return (int(k1['x']), int(k1['y']))
                
                t = (current_time - k1['time']) / duration
                
                # Linear Interpolation
                x = k1['x'] + (k2['x'] - k1['x']) * t
                y = k1['y'] + (k2['y'] - k1['y']) * t
                
                return (int(x), int(y))
                
        return None
