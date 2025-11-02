import torch
import torch.nn as nn
import torchvision.transforms as transforms
import cv2
from PIL import Image

class CardNet(nn.Module):               
    def __init__(self, num_classes=13): 
        super(CardNet, self).__init__()
        self.net = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=False)
        self.net.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.net(x)

model = CardNet(num_classes=13)  
state_dict = torch.load("card_detectionmodel.pth", map_location="cpu")
model.load_state_dict(state_dict)
model.eval()
classes = ["Ace","2","3","4","5","6","7","8","9","10","Jack","Queen","King"]

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break

    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    input_tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)
        _, pred = torch.max(output, 1)
        label = classes[pred.item()]

    cv2.putText(frame, f"Card: {label}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow("Card Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()

