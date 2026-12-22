from ultralytics import YOLO
model = YOLO('D:\\Football Analysis Project\\training\\runs\\detect\\train-2\\weights\\best.pt')

results = model.predict("D:\\Football Analysis Project\\Input_videos\\vid_1.mp4",save=True)
print(results[0])
print('================================')
for box in results[0].boxes:
    print(box)