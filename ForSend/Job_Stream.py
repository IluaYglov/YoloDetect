from ultralytics import YOLO
from ultralytics import solutions
from ultralytics.utils.downloads import safe_download
from ultralytics.utils.plotting import Annotator, colors
from collections import defaultdict
from datetime import datetime
import cv2
import os
import numpy as np
import re
import json
import time
import requests
import socket
import torch
from PIL import Image
from torchvision import transforms as T
import sys
# На сервере филиала была проблема с этой библиотекой
try:
    import sqlite3
except ImportError:
    import pysqlite3
    sys.modules['sqlite3'] = pysqlite3

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


CAMERA_URL = "rtsp:" # ссылка на подключение к камере
MODEL_NAME = "yolo11n_dataset2.0_C.N.H_23.03.2026_70ep"
MODEL_PATH = os.path.join("models", f"{MODEL_NAME}.pt")
REGION_POINTS = [(500, 800), (1800, 800), (1800, 1400), (500, 1400)]
PADDING = 30 # Отступ для обрезки номера
API_URL = "http:"  # сслыка для POST
API_KEY = "" 
output_video_path = f"{MODEL_NAME}_analysis.mp4"

model = YOLO(MODEL_PATH, task="detect")

#Загрузка парсек для номеров
parseq = torch.hub.load("baudm/parseq", "parseq", pretrained=True).eval()
img_transform = T.Compose([
    T.Resize(parseq.hparams.img_size, T.InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(0.5, 0.5),
])


def find_centerX(X1,X2):
    x1 = int(X1)       
    x2 = int(X2)
    return (x1+(x2-x1)/2)

def check_number(number_str):
    """Проверка контрольной суммы номера вагона"""
    digits_only = re.sub(r'\D', '', number_str)
    if len(digits_only) != 8:
        return False
    
    wagon_digits = [int(d) for d in digits_only[:7]]
    control_digit = int(digits_only[7])
    
    total = 0
    for i, digit in enumerate(wagon_digits):
        product = digit * 2 if i % 2 == 0 else digit * 1
        total += product // 10 + product % 10
    
    calculated_control = (10 - (total % 10)) % 10
    return digits_only if calculated_control == control_digit else False

def read_number_par( im0,x1,x2,y1,y2, parseq, img_transform):
    """Чтение номера вагона с помощью Parseq"""
    # Вырезаем 
    plate_roi = im0[y1:y2, x1:x2]
    
    # Конвертировать в RGB
    plate_rgb = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(plate_rgb)
    
    # Заданная трансформация
    inp = img_transform(img).unsqueeze(0)
    
    # Предсказание
    with torch.no_grad():
        logits = parseq(inp)
        pred = logits.softmax(-1)
    
    # Декодирование
    label, confidence = parseq.tokenizer.decode(pred)
    text = label[0] if isinstance(label, (list, tuple)) else label
    
    # Извлекаем цифры и проверяем
    digits_only = "".join(ch for ch in text if ch.isdigit())
    valid_number = check_number(digits_only)
    
    return valid_number
      
def save_train_json(wagons,train_counter ):
    """Сохранение json в папку"""
    output_filename =  f"train_{train_counter}_result.json"
    with open(output_filename, 'w', encoding='utf-8') as f:
        json.dump(wagons, f, ensure_ascii=False, indent=2)
    
    #return output_filename

def send_wagons_to_api(wagons_data, api_url, api_key):
    """Отправка json POST запросом"""
    headers = {
        "XApiKey": api_key,
        "Content-Type": "application/json"
    }
    #print(json.dumps(wagons_data, indent=2, ensure_ascii=False))
    try:
        response = requests.post(
            api_url, 
            json=wagons_data, 
            headers=headers,
            timeout=10  
        )
        
        
        if response.status_code == 200:
            print("Отправлено")
            
    except :
        print("Ошибка")
        return False
 
def init_camera(camera_url, max_retries=15): 
    """Подключение камеры"""
    for i in range(max_retries):
        cap = cv2.VideoCapture(camera_url)
        if not cap.isOpened():
            print("Не удалось подключиться")
            time.sleep(2)
            continue
        
        cap.set(cv2.CAP_PROP_BUFFERSIZE,1) #1 кадр в буфере 
        
        success, im0 = cap.read()
        if success and im0 is not None:
            print("Камера подключена")
            return cap
        else:
            print("Кадры не приходят")
            cap.release()
            time.sleep(2)
    
    raise ConnectionError(f"Не удалось подключиться после {max_retries} попыток")

def process_stream(camera_url, output_file, model, region_points, api_url, api_key, parseq, img_transform):
    """Основная функция"""
    cap = init_camera(camera_url)
    
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # video_writer = cv2.VideoWriter(output_file, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    counter = solutions.ObjectCounter(
        show=False,        
        region=region_points,  
        model=model,      
               
    )
    wagons = [{
        "wagon_id": 1,
        "number": None,
        "helm": False,
    }]
        
    prev_total_couplers = 1  
    prev_total_helm = 0  
    train_counter = 1
    flag = True #для обновления списка вагонов
    x_center = w / 2
    fps_status = []
    inferens_time = []
        
    while True:
        success, im0 = cap.read()
        if not success or im0 is None:
            print("Потеря связи с камерой, переподключение")
            cap.release()
            time.sleep(1)
            cap = init_camera(camera_url)
            continue
        frame_time_start = time.time()
        results = counter(im0)
        
        classwise_count = getattr(results, 'classwise_count', {})
        # счетчик сцепок
        current_in_coupler = classwise_count.get('coupler', {}).get('IN', 0)
        current_out_coupler = classwise_count.get('coupler', {}).get('OUT', 0)
        current_total_couplers = current_in_coupler + current_out_coupler+1
        # счетчик крайних сцепок
        current_in_end_coupler = classwise_count.get('end_coupler', {}).get('IN', 0)
        current_out_end_coupler = classwise_count.get('end_coupler', {}).get('OUT', 0)
        current_total_end_couplers = current_in_end_coupler + current_out_end_coupler
        #счетчик штурвалов
        current_in_helm = classwise_count.get('helm', {}).get('IN', 0)
        current_out_helm = classwise_count.get('helm', {}).get('OUT', 0)
        current_total_helm = current_in_helm + current_out_helm
        
        
        # Если счетчик увеличился, добавляем новый вагон в список
        if current_total_couplers > prev_total_couplers:
            wagons.append({
                "wagon_id": current_total_couplers,
                "number": None,
                "helm": False,
                
            })
        elif current_total_end_couplers > prev_total_end_couplers and len(wagons)!=1:
                save_train_json(wagons, train_counter) 
                #send_wagons_to_api(wagons, api_url, api_key)
                train_counter+=1
                wagons = [{
                        "wagon_id": 1,
                        "number": None,
                        "helm": False,
                    }]
                prev_total_helm = 0 
                counter.in_count = 0
                counter.out_count = 0
                counter.counted_ids = []  # Очищаем список отслеживаемых ID
                counter.classwise_count = defaultdict(lambda: {"IN": 0, "OUT": 0})

        #Обновляем счетчик сцепок    
        prev_total_couplers = current_total_couplers 
        prev_total_end_couplers = current_total_end_couplers 
        
        
        detect_results = model.predict(im0, verbose=False)[0]
        
        if detect_results.boxes is not None:
            boxes = detect_results.boxes.xyxy.cpu()
            clss = detect_results.boxes.cls.cpu()
            confs = detect_results.boxes.conf.cpu()

            
            ann = Annotator(im0, line_width=3)
            # Если нашли номер и у вагона ещё не распознан
            if wagons[-1]["number"] is None and 1 in clss:
                for cls_id, box, conf in zip(clss, boxes, confs):
                    if int(cls_id) == 1 and conf > 0.5:
                        x1 = max(int(box[0]) - PADDING, 0)
                        y1 = max(int(box[1]) - PADDING, 0)
                        x2 = min(int(box[2]) + PADDING, w)
                        y2 = min(int(box[3]) + PADDING, h)
                        x_center_number = x1 + (x2 - x1) / 2
                        # Распознаем только номера в центре +- 300 пикселей
                        if abs(x_center - x_center_number) < 300:
                            current_num = read_number_par(im0, x1, x2, y1, y2, parseq, img_transform)
                            if current_num and (len(wagons) == 1 or wagons[-2]["number"] != current_num):
                                wagons[-1]["number"] = current_num
            
            # Нашли штурвал (у текущего вагона ещё не находили штурвал и увеличился счётчик уникальных)
            if wagons[-1]["helm"] == False and current_total_helm > prev_total_helm and 2 in clss:
                for cls_id, box, conf in zip(clss, boxes, confs):
                    if int(cls_id) == 2 and conf > 0.5:
                        helm_center = find_centerX(box[0], box[2])
                        if ( abs(x_center-helm_center) < 300):
                            wagons[-1]["helm"] = True
                            prev_total_helm = current_total_helm

        # video_writer.write(results.plot_im if hasattr(results, 'plot_im') else im0)
        
        # frame_time = time.time() - frame_time_start
        # inferens_fps = 1.0 / frame_time    
        # fps_status.append(inferens_fps)
        # if len(fps_status) > 30:
        #     fps_status.pop(0)
        # avg_fps = sum(fps_status)/len(fps_status)

    cap.release()
    cv2.destroyAllWindows()
    
    return wagons, len(wagons)



if __name__ == "__main__":

    try:
        wagons_list, total_wagons = process_stream(
            camera_url=CAMERA_URL,
            output_file=output_video_path,
            model=model,
            region_points=REGION_POINTS,
            api_url=API_URL,
            api_key=API_KEY,
            parseq=parseq,
            img_transform=img_transform
        )        
    except Exception as e:
        print(f"Ошибка: {e}")