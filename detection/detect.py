from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # load a pretrained YOLOv8n model

results = model("assets/test.jpg")  # predict on an image

for result in results:
    for box in result.boxes:
        class_id = int(box.cls.item())
        x1, y1, x2, y2 = box.xyxy[0]

        # box.cls.item() gives you the class ID as a plain number
        # model.names[...] maps that ID to a name
        # box.conf.item() gives you confidence
        # box.xyxy has the coordinates
        # top left coordinate and bottom right coordinate of the bounding box
        print(model.names[class_id] , round(box.conf.item() , 2) , int(x1.item()) , int(y1.item()) , int(x2.item()) , int(y2.item()))