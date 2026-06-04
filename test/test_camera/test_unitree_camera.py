from g1_control.camera.unitree_camera.unitree_camera_sub import UnitreeCameraSub
from loop_rate_limiters import RateLimiter

if __name__ == "__main__":
    camera_sub = UnitreeCameraSub()
    rate = RateLimiter(frequency=30)
    while True:
        imgs = camera_sub.get_latest()
        if imgs is not None:
            for name, img in imgs.items():
                print(f"{name} image shape: {img.shape}")
        rate.sleep()
