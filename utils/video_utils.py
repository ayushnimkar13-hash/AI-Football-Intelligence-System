import cv2

def read_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    return frames


def save_video(output_video_frames, output_video_path, fps):

    if len(output_video_frames) == 0:
        raise ValueError("No frames available to save")

    if fps <= 0:
        raise ValueError("Invalid video FPS")

    height, width = output_video_frames[0].shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*'XVID')

    out = cv2.VideoWriter(
        output_video_path,
        fourcc,
        float(fps),
        (width, height)
    )

    if not out.isOpened():
        raise RuntimeError("Could not open video writer")

    for frame in output_video_frames:
        out.write(frame)

    out.release()

    print(f"Video exported at {fps:.2f} FPS")