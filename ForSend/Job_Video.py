from ultralytics import YOLO
from ultralytics import solutions
from ultralytics.utils.downloads import safe_download
from ultralytics.utils.plotting import Annotator, colors
from collections import defaultdict
import cv2
import os
import numpy as np
import re
import json
import time
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from PIL import Image
from torchvision import transforms as T

# Загрузка модели
model_name = "yolo11n_dataset2.0_C.N.H_23.03.2026_70ep"


model_path = os.path.join("models", f"{model_name}.pt")
video_path =  "Test_video_2_sost.mp4"
output_video_path = f"{video_path}_{model_name}_analysis.avi"
region_points = [(500, 800), (2500, 800), (2500, 1400), (500, 1400)]

padding = 30

model = YOLO(model_path, task="detect")

def find_centerX(X1,X2):
    """Нахождение центра"""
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
   
    output_filename =  f"{video_path}_{model_name}_train_{train_counter}_result.json"
    with open(output_filename, 'w', encoding='utf-8') as f:
        json.dump(wagons, f, ensure_ascii=False, indent=2)
    
    #return output_filename

def process_wagon_video(video_path, output_path, model, region_points):
    """Обработка видео"""

    cap = cv2.VideoCapture(video_path)
    assert cap.isOpened(), "Ошибка чтения видео"

    #Инициализация парсек
    parseq = torch.hub.load("baudm/parseq", "parseq", pretrained=True).eval()

    img_transform = T.Compose([
    T.Resize(parseq.hparams.img_size, T.InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(0.5, 0.5),
    ])
    
    
    w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
    video_writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    
    # Счётчик
    counter = solutions.ObjectCounter(
        show=False,        
        region=region_points,  
        model=model,      
        device=0         
    )
    
    # Список вагонов
    wagons = [{
                "wagon_id": 1,
                "number": None,
                "helm": False,
                }]  
    
    prev_total_couplers = 1  # Предыдущее значение счетчика сцепок
    prev_total_end_couplers = 0
    prev_total_helm = 0  # Предыдущее значение счетчика штурвала
    train_counter = 1
    flag=True  
    x_center = w/2
    flag_dir_move=False 
   

    while cap.isOpened():
   
        success, im0 = cap.read()

        if not success:
            break

        results = counter(im0)  # Обновляем счетчики IN/OUT

        classwise_count = getattr(results, 'classwise_count', {})
        # счетчик сцепок
        current_in_coupler = classwise_count.get('coupler', {}).get('IN', 0)
        current_out_coupler = classwise_count.get('coupler', {}).get('OUT', 0)
        current_total_couplers = current_in_coupler + current_out_coupler+1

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
        detect_results = model.predict(im0, verbose=False, device=0)[0]
      
        # Проверка наличия объектов
        if detect_results.boxes is not None:
            boxes = detect_results.boxes.xyxy.cpu()
            clss = detect_results.boxes.cls.cpu()
            confs = detect_results.boxes.conf.cpu()
        else:
            boxes, clss, confs = [], [], [] 
    
        # Если нашли номер и у вагона ещё не распознан
        if wagons[-1]["number"] == None and 1 in clss:
            for cls_id, box, conf in zip(clss, boxes, confs):
                if int(cls_id) == 1 and conf > 0.5:  # Только номера с уверенностью >0.5
                    x1 = max(int(box[0]) - padding, 0)
                    y1 = max(int(box[1]) - padding, 0)
                    x2 = min(int(box[2]) + padding, w)
                    y2 = min(int(box[3]) + padding, h)
                    x_center_number = x1+(x2-x1)/2
                    if ( abs(x_center-x_center_number) < 500):
                        current_num = read_number_par( im0,x1,x2,y1,y2, parseq, img_transform)
                        if current_num and (len(wagons) == 1 or wagons[-2]["number"] != current_num):
                            wagons[-1]["number"] = current_num
        
        # Нашли штурвал (у текущего вагона ещё не находили штурвал и увеличился счётчик уникальных)
        if wagons[-1]["helm"] == False and current_total_helm > prev_total_helm and 2 in clss : 
            for cls_id, box, conf in zip(clss, boxes, confs):
                if int(cls_id) == 2 and conf > 0.5:  # Только номера с уверенностью >0.5
                    helm_center = find_centerX(box[0], box[2])
                    if ( abs(x_center-helm_center) < 300):
                        wagons[-1]["helm"] = True
                        prev_total_helm = current_total_helm

        #Запись
        video_writer.write(results.plot_im if hasattr(results, 'plot_im') else im0)
    
    cap.release()
    video_writer.release()
    
    return wagons, len(wagons)


if __name__ == "__main__":
    all=0
    start = time.time()
    wagons_list, total_wagons = process_wagon_video(video_path, output_video_path, model, region_points)
    all = time.time()-start
    result_json = {
        "video": video_path,
        "total_wagons": total_wagons,
        "wagons": wagons_list,
    }
    
    print(json.dumps(result_json, ensure_ascii=False, indent=2))
    
    with open(f"{video_path}_{model_name}_wagons_result.json", 'w', encoding='utf-8') as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)
    print(f"Общее время выполнения:{all}")
  