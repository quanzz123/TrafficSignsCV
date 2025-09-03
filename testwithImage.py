import numpy as np
import cv2
import pickle

#############################################
imagePath = "D:/WORKSPACE/CV/OpenCVTutorial/TrafficSigns/testImages/img.png"  # ← Thay bằng tên file ảnh của bạn
threshold = 0.75
font = cv2.FONT_HERSHEY_SIMPLEX
#############################################

# LOAD TRAINED MODEL
with open("model_trained.p", "rb") as pickle_in:
    model = pickle.load(pickle_in)

# ==== IMAGE PROCESSING ==== #
def grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def equalize(img):
    return cv2.equalizeHist(img)

def preprocessing(img):
    img = grayscale(img)
    img = equalize(img)
    img = img / 255.0
    return img

# ==== CLASS NAME MAPPER ==== #
def getClassName(classNo):
    classDict = {
        0: 'Speed Limit 20 km/h', 1: 'Speed Limit 30 km/h', 2: 'Speed Limit 50 km/h',
        3: 'Speed Limit 60 km/h', 4: 'Speed Limit 70 km/h', 5: 'Speed Limit 80 km/h',
        6: 'End of Speed Limit 80 km/h', 7: 'Speed Limit 100 km/h', 8: 'Speed Limit 120 km/h',
        9: 'No passing', 10: 'No passing for vehicles > 3.5 tons', 11: 'Right-of-way at next intersection',
        12: 'Priority road', 13: 'Yield', 14: 'Stop', 15: 'No vehicles',
        16: 'Vehicles > 3.5 tons prohibited', 17: 'No entry', 18: 'General caution',
        19: 'Dangerous curve to the left', 20: 'Dangerous curve to the right', 21: 'Double curve',
        22: 'Bumpy road', 23: 'Slippery road', 24: 'Road narrows on the right',
        25: 'Road work', 26: 'Traffic signals', 27: 'Pedestrians', 28: 'Children crossing',
        29: 'Bicycles crossing', 30: 'Beware of ice/snow', 31: 'Wild animals crossing',
        32: 'End of all speed and passing limits', 33: 'Turn right ahead', 34: 'Turn left ahead',
        35: 'Ahead only', 36: 'Go straight or right', 37: 'Go straight or left',
        38: 'Keep right', 39: 'Keep left', 40: 'Roundabout mandatory',
        41: 'End of no passing', 42: 'End of no passing for vehicles > 3.5 tons'
    }
    return classDict.get(classNo, "Unknown")

# ==== LOAD IMAGE ==== #
imgOriginal = cv2.imread(imagePath)

if imgOriginal is None:
    print(f"❌ Không tìm thấy ảnh: {imagePath}")
    exit()

# ==== PROCESS ==== #
img = cv2.resize(imgOriginal, (32, 32))
img = preprocessing(img)
img = img.reshape(1, 32, 32, 1)

# ==== PREDICT ==== #
predictions = model.predict(img)
classIndex = int(np.argmax(predictions))
probabilityValue = np.max(predictions)

# ==== DISPLAY ==== #
if probabilityValue > threshold:
    className = getClassName(classIndex)
    cv2.putText(imgOriginal, f"{classIndex} {className}", (20, 40), font, 0.8, (0, 0, 255), 2)
    cv2.putText(imgOriginal, f"{round(probabilityValue * 100, 2)}%", (20, 80), font, 0.8, (0, 0, 255), 2)

cv2.imshow("Traffic Sign Recognition", imgOriginal)
cv2.waitKey(0)
cv2.destroyAllWindows()
