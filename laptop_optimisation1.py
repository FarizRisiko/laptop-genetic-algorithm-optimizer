# =====================================================================
# STANDARD LIBRARY IMPORTS
# =====================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
#  MANUAL DATASET
# ==========================================
manual_data = [
    {"model_name": "HP Pavilion 15-A", "brand": "HP", "processor_name": "12th Gen Core i5", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 72, "price": 3485},
    {"model_name": "Lenovo IdeaPad 3-A", "brand": "Lenovo", "processor_name": "11th Gen Core i7", "ram(GB)": 16, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 74, "price": 3199},
    {"model_name": "Asus Vivobook 14-A", "brand": "Asus", "processor_name": "11th Gen Core i5", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 79, "price": 4282},
    {"model_name": "Asus Rog Zephyrus G14", "brand": "Asus", "processor_name": "Ryzen 5-5500H", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 68, "price": 3215},
    {"model_name": "MSI Modern 14-A", "brand": "MSI", "processor_name": "10th Gen Core i5", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 50, "price": 2456},
    {"model_name": "Dell Inspiron 15-A", "brand": "Dell", "processor_name": "11th Gen Core i5", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 67, "price": 2999},
    {"model_name": "Acer Swift 3-A", "brand": "Acer", "processor_name": "Ryzen 7-5700U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 78, "price": 3599},
    {"model_name": "MacBook Air M1-Base", "brand": "Apple", "processor_name": "Apple M1", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 82, "price": 4399},
    {"model_name": "Lenovo ThinkPad E14", "brand": "Lenovo", "processor_name": "12th Gen Core i7", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 85, "price": 4282},
    {"model_name": "HP Victus 16-Gaming", "brand": "HP", "processor_name": "Ryzen 5-5600H", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 75, "price": 3899},
    {"model_name": "Asus TUF Gaming A15", "brand": "Asus", "processor_name": "Ryzen 7-6800H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 84, "price": 4199},
    {"model_name": "HP Envy x360-Convert", "brand": "HP", "processor_name": "Ryzen 5-7530U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 76, "price": 3999},
    {"model_name": "Lenovo Yoga Slim 7", "brand": "Lenovo", "processor_name": "12th Gen Core i7", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 89, "price": 4599},
    {"model_name": "MSI Katana GF66", "brand": "MSI", "processor_name": "11th Gen Core i7", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 80, "price": 4450},
    {"model_name": "Acer Aspire 5-HDD", "brand": "Acer", "processor_name": "11th Gen Core i3", "ram(GB)": 4, "ssd(GB)": 256, "Hard Disk(GB)": 1000, "spec_score": 42, "price": 1999},
    {"model_name": "Dell Vostro 3510", "brand": "Dell", "processor_name": "11th Gen Core i3", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 1000, "spec_score": 45, "price": 2250},
    {"model_name": "Acer Predator Helios", "brand": "Acer", "processor_name": "12th Gen Core i7", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 93, "price": 5899},
    {"model_name": "Asus ZenBook 13", "brand": "Asus", "processor_name": "Core i7-1165G7", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 81, "price": 4150},
    {"model_name": "Lenovo Legion 5-Fhd", "brand": "Lenovo", "processor_name": "Ryzen 7-5800H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 88, "price": 4399},
    {"model_name": "Surface Laptop 4", "brand": "Microsoft", "processor_name": "Core i5-1135G7", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 70, "price": 3950},
    {"model_name": "HP Pavilion 14-B", "brand": "HP", "processor_name": "11th Gen Core i5", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 66, "price": 3100},
    {"model_name": "Lenovo IdeaPad 5-B", "brand": "Lenovo", "processor_name": "Ryzen 5-5625U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 71, "price": 3350},
    {"model_name": "Asus Vivobook 15-B", "brand": "Asus", "processor_name": "Core i3-1215U", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 52, "price": 2150},
    {"model_name": "Dell Inspiron 14-B", "brand": "Dell", "processor_name": "Ryzen 7-5700U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 77, "price": 3499},
    {"model_name": "Acer Swift Go 14", "brand": "Acer", "processor_name": "13th Gen Core i5", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 78, "price": 3899},
    {"model_name": "MSI Prestige 14", "brand": "MSI", "processor_name": "12th Gen Core i7", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 84, "price": 4699},
    {"model_name": "Huawei MateBook D15", "brand": "Huawei", "processor_name": "11th Gen Core i5", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 64, "price": 2799},
    {"model_name": "MacBook Air M2-Base", "brand": "Apple", "processor_name": "Apple M2", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 88, "price": 5299},
    {"model_name": "Lenovo ThinkPad L14", "brand": "Lenovo", "processor_name": "Core i5-1235U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 70, "price": 3850},
    {"model_name": "HP ProBook 440 G9", "brand": "HP", "processor_name": "Core i5-1240P", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 75, "price": 4120},
    {"model_name": "Asus ExpertBook B1", "brand": "Asus", "processor_name": "11th Gen Core i3", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 46, "price": 1999},
    {"model_name": "Dell Latitude 3420", "brand": "Dell", "processor_name": "Core i5-1145G7", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 68, "price": 3550},
    {"model_name": "Acer Spin 3-Touch", "brand": "Acer", "processor_name": "Core i5-1135G7", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 67, "price": 3199},
    {"model_name": "MSI Stealth 15M", "brand": "MSI", "processor_name": "Core i7-1260P", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 82, "price": 4999},
    {"model_name": "Gigabyte G5 GD", "brand": "Gigabyte", "processor_name": "Core i5-11400H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 74, "price": 3699},
    {"model_name": "HP 15s-Du3517TU", "brand": "HP", "processor_name": "Core i3-1115G4", "ram(GB)": 4, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 40, "price": 1750},
    {"model_name": "Lenovo V15 G2", "brand": "Lenovo", "processor_name": "Ryzen 3-5300U", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 48, "price": 1890},
    {"model_name": "Asus Chromebook Flip", "brand": "Asus", "processor_name": "Core m3-8100Y", "ram(GB)": 4, "ssd(GB)": 128, "Hard Disk(GB)": 0, "spec_score": 25, "price": 1499},
    {"model_name": "Xiaomi RedmiBook 15", "brand": "Xiaomi", "processor_name": "Core i3-1115G4", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 43, "price": 1899},
    {"model_name": "Realme Book Slim", "brand": "Realme", "processor_name": "Core i5-1135G7", "brand_new": "Yes", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 69, "price": 2899},
    {"model_name": "HP Pavilion 15-C", "brand": "HP", "processor_name": "Ryzen 5-5500U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 65, "price": 2850},
    {"model_name": "Lenovo IdeaPad 3-C", "brand": "Lenovo", "processor_name": "Ryzen 5-5625U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 67, "price": 2690},
    {"model_name": "Asus Vivobook Pro 15", "brand": "Asus", "processor_name": "Ryzen 5-5600H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 77, "price": 3899},
    {"model_name": "Dell Inspiron 15-C", "brand": "Dell", "processor_name": "Core i7-1165G7", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 79, "price": 3999},
    {"model_name": "Acer Aspire 7", "brand": "Acer", "processor_name": "Core i5-12450H", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 72, "price": 3299},
    {"model_name": "MSI Cyborg 15", "brand": "MSI", "processor_name": "Core i7-12650H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 83, "price": 4599},
    {"model_name": "Lenovo ThinkPad T14", "brand": "Lenovo", "processor_name": "Core i5-1135G7", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 75, "price": 4350},
    {"model_name": "HP ProBook 450 G9", "brand": "HP", "processor_name": "Core i7-1255U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 81, "price": 4400},
    {"model_name": "Asus ZenBook 14 OLED", "brand": "Asus", "processor_name": "Ryzen 5-7530U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 78, "price": 4199},
    {"model_name": "Dell Vostro 3420", "brand": "Dell", "processor_name": "Core i5-1235U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 69, "price": 2899},
    {"model_name": "Acer Swift X", "brand": "Acer", "processor_name": "Ryzen 7-5800U", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 85, "price": 4399},
    {"model_name": "MSI Modern 15", "brand": "MSI", "processor_name": "Ryzen 7-5700U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 76, "price": 3199},
    {"model_name": "MacBook Air M1-16GB", "brand": "Apple", "processor_name": "Apple M1", "ram(GB)": 16, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 86, "price": 4999},
    {"model_name": "Surface Laptop Go 2", "brand": "Microsoft", "processor_name": "Core i5-1135G7", "ram(GB)": 8, "ssd(GB)": 128, "Hard Disk(GB)": 0, "spec_score": 63, "price": 3150},
    {"model_name": "Huawei MateBook 14", "brand": "Huawei", "processor_name": "Core i5-1240P", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 77, "price": 3999},
    {"model_name": "Gigabyte U4 UD", "brand": "Gigabyte", "processor_name": "Core i7-1195G7", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 82, "price": 3999},
    {"model_name": "HP EliteBook 840 G8", "brand": "HP", "processor_name": "Core i5-1135G7", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 76, "price": 4390},
    {"model_name": "Lenovo ThinkBook 14", "brand": "Lenovo", "processor_name": "Core i5-1235U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 68, "price": 3050},
    {"model_name": "Asus Rog Strix G15", "brand": "Asus", "processor_name": "Ryzen 7-4800H", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 76, "price": 3999},
    {"model_name": "Dell Latitude 5420", "brand": "Dell", "processor_name": "Core i5-1135G7", "ram(GB)": 16, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 71, "price": 4100},
    {"model_name": "HP Pavilion 15-D", "brand": "HP", "processor_name": "12th Gen Core i7", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 83, "price": 4299},
    {"model_name": "Lenovo IdeaPad 5 Pro", "brand": "Lenovo", "processor_name": "Ryzen 7-6800HS", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 86, "price": 4399},
    {"model_name": "Asus Vivobook 16X", "brand": "Asus", "processor_name": "Ryzen 5-5600H", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 73, "price": 2999},
    {"model_name": "Dell Inspiron 16", "brand": "Dell", "processor_name": "Core i5-1235U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 74, "price": 3699},
    {"model_name": "Acer Aspire 5-Slim", "brand": "Acer", "processor_name": "Ryzen 5-5500U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 65, "price": 2399},
    {"model_name": "MSI Thin GF63", "brand": "MSI", "processor_name": "Core i5-12450H", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 72, "price": 3199},
    {"model_name": "Lenovo ThinkPad E15", "brand": "Lenovo", "processor_name": "Core i5-1135G7", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 70, "price": 3650},
    {"model_name": "HP Victus 15", "brand": "HP", "processor_name": "Core i5-12450H", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 73, "price": 3399},
    {"model_name": "Asus TUF Dash F15", "brand": "Asus", "processor_name": "Core i7-12650H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 84, "price": 4380},
    {"model_name": "HP Envy 13", "brand": "HP", "processor_name": "Core i5-1135G7", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 72, "price": 3799},
    {"model_name": "Lenovo Yoga 7i", "brand": "Lenovo", "processor_name": "Core i5-1240P", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 78, "price": 4299},
    {"model_name": "MSI Pulse GL66", "brand": "MSI", "processor_name": "Core i7-12700H", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 90, "price": 5499},
    {"model_name": "Acer TravelMate P2", "brand": "Acer", "processor_name": "Core i5-1135G7", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 62, "price": 2899},
    {"model_name": "Dell Vostro 3520", "brand": "Dell", "processor_name": "Core i5-1235U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 68, "price": 2690},
    {"model_name": "Infinix InBook X2", "brand": "Infinix", "processor_name": "Core i3-1005G1", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 40, "price": 1699},
    {"model_name": "Asus ZenBook Duo 14", "brand": "Asus", "processor_name": "Core i7-1165G7", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 83, "price": 5299},
    {"model_name": "Lenovo Legion 5-Sleek", "brand": "Lenovo", "processor_name": "Ryzen 5-5600H", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 76, "price": 3899},
    {"model_name": "Surface Pro 8", "brand": "Microsoft", "processor_name": "Core i5-1135G7", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 73, "price": 4399},
    {"model_name": "Huawei MateBook X Pro", "brand": "Huawei", "processor_name": "Core i7-1165G7", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 86, "price": 6299},
    {"model_name": "Gigabyte Aorus 5", "brand": "Gigabyte", "processor_name": "Core i7-12700H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 87, "price": 4999},
    {"model_name": "HP Pavilion 14-C", "brand": "HP", "processor_name": "Core i7-1255U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 80, "price": 4199},
    {"model_name": "Lenovo ThinkBook 15", "brand": "Lenovo", "processor_name": "Ryzen 5-5500U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 66, "price": 2899},
    {"model_name": "Asus Vivobook S14", "brand": "Asus", "processor_name": "Core i5-12500H", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 75, "price": 3499},
    {"model_name": "Dell Latitude 3520", "brand": "Dell", "processor_name": "Core i3-1115G4", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 48, "price": 2450},
    {"model_name": "Acer Swift 5", "brand": "Acer", "processor_name": "Core i7-1260P", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 85, "price": 4799},
    {"model_name": "MSI Delta 15", "brand": "MSI", "processor_name": "Ryzen 9-5900HX", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 92, "price": 5999},
    {"model_name": "Chuwi CoreBook X", "brand": "Chuwi", "processor_name": "Core i5-10210U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 53, "price": 1899},
    {"model_name": "Nokia PureBook X14", "brand": "Nokia", "processor_name": "Core i5-10300H", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 58, "price": 2299},
    {"model_name": "Lenovo V14 G3", "brand": "Lenovo", "processor_name": "Core i3-1215U", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 51, "price": 1999},
    {"model_name": "HP Chromebook 14", "brand": "HP", "processor_name": "Celeron N4500", "ram(GB)": 4, "ssd(GB)": 64, "Hard Disk(GB)": 0, "spec_score": 18, "price": 1199},
    {"model_name": "Asus E410MA", "brand": "Asus", "processor_name": "Celeron N4020", "ram(GB)": 4, "ssd(GB)": 128, "Hard Disk(GB)": 0, "spec_score": 16, "price": 1099},
    {"model_name": "Dell Inspiron 15-Basic", "brand": "Dell", "processor_name": "Celeron N4020", "ram(GB)": 4, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 19, "price": 1399},
    {"model_name": "Acer Aspire 3", "brand": "Acer", "processor_name": "Ryzen 3-3250U", "ram(GB)": 4, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 30, "price": 1499},
    {"model_name": "Lenovo IdeaPad 1", "brand": "Lenovo", "processor_name": "Ryzen 3-7320U", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 49, "price": 1799},
    {"model_name": "HP 14s-Fq1089AU", "brand": "HP", "processor_name": "Ryzen 3-5300U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 52, "price": 1999},
    {"model_name": "Asus Vivobook Go 15", "brand": "Asus", "processor_name": "Ryzen 5-7520U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 58, "price": 2299},
    {"model_name": "Dell Inspiron 14-Compact", "brand": "Dell", "processor_name": "Core i3-1215U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 55, "price": 2399},
    {"model_name": "Acer Extensa 15", "brand": "Acer", "processor_name": "Core i3-1115G4", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 44, "price": 1699},
    {"model_name": "MSI Modern 14-B", "brand": "MSI", "processor_name": "Ryzen 5-5500U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 64, "price": 2399},
    {"model_name": "HP Pavilion 15-E", "brand": "HP", "processor_name": "Core i5-1335U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 76, "price": 3699},
    {"model_name": "Lenovo IdeaPad Slim 5", "brand": "Lenovo", "processor_name": "Ryzen 7-7730U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 79, "price": 3799},
    {"model_name": "Asus Vivobook S15", "brand": "Asus", "processor_name": "Ryzen 7-5800H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 81, "price": 3950},
    {"model_name": "Dell Inspiron 16-Office", "brand": "Dell", "processor_name": "Core i7-1255U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 80, "price": 4299},
    {"model_name": "Acer Swift 3-Oled", "brand": "Acer", "processor_name": "Core i5-12500H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 77, "price": 4199},
    {"model_name": "MSI Prestige 15", "brand": "MSI", "processor_name": "Core i7-1280P", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 86, "price": 4999},
    {"model_name": "MacBook Air M2-ProSpec", "brand": "Apple", "processor_name": "Apple M2", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 91, "price": 6499},
    {"model_name": "Surface Laptop 5", "brand": "Microsoft", "processor_name": "Core i7-1255U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 82, "price": 5499},
    {"model_name": "Lenovo ThinkPad X1 Carbon", "brand": "Lenovo", "processor_name": "Core i7-1260P", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 88, "price": 6999},
    {"model_name": "HP EliteBook x360", "brand": "HP", "processor_name": "Core i7-1165G7", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 81, "price": 4999},
    {"model_name": "Asus Rog Flow X13", "brand": "Asus", "processor_name": "Ryzen 9-6900HS", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 94, "price": 6299},
    {"model_name": "Dell XPS 13", "brand": "Dell", "processor_name": "Core i5-1230U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 73, "price": 4499},
    {"model_name": "Acer Predator Triton", "brand": "Acer", "processor_name": "Core i7-12700H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 87, "price": 5299},
    {"model_name": "MSI Creator M16", "brand": "MSI", "processor_name": "Core i7-12700H", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 89, "price": 5699},
    {"model_name": "Gigabyte Aero 14", "brand": "Gigabyte", "processor_name": "Core i7-13700H", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 92, "price": 6199},
    {"model_name": "HP Envy 16", "brand": "HP", "processor_name": "Core i7-12700H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 86, "price": 4899},
    {"model_name": "Lenovo Yoga 9i", "brand": "Lenovo", "processor_name": "Core i7-1260P", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 87, "price": 5999},
    {"model_name": "Asus ZenBook Pro 14", "brand": "Asus", "processor_name": "Core i7-12700H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 85, "price": 4999},
    {"model_name": "Dell Latitude 7420", "brand": "Dell", "processor_name": "Core i7-1185G7", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 80, "price": 4650},
    {"model_name": "Huawei MateBook X", "brand": "Huawei", "processor_name": "Core i5-10210U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 65, "price": 3899},
    {"model_name": "HP Pavilion 14-D", "brand": "HP", "processor_name": "Ryzen 5-7520U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 60, "price": 2499},
    {"model_name": "Lenovo ThinkPad E14 Gen4", "brand": "Lenovo", "processor_name": "Ryzen 5-5625U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 69, "price": 3450},
    {"model_name": "Asus Vivobook 15 OLED", "brand": "Asus", "processor_name": "Core i5-1235U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 71, "price": 3199},
    {"model_name": "Dell Vostro 3430", "brand": "Dell", "processor_name": "Core i3-1305U", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 53, "price": 2299},
    {"model_name": "Acer Aspire 5-New", "brand": "Acer", "processor_name": "Core i5-1335U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 72, "price": 2899},
    {"model_name": "MSI Modern 14-C", "brand": "MSI", "processor_name": "Core i3-1215U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 52, "price": 2199},
    {"model_name": "Lenovo IdeaPad Slim 3i", "brand": "Lenovo", "processor_name": "Core i3-1215U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 52, "price": 2099},
    {"model_name": "HP 15s-Fq5111TU", "brand": "HP", "processor_name": "Core i5-1235U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 68, "price": 2799},
    {"model_name": "Asus Vivobook Go 14", "brand": "Asus", "processor_name": "Celeron N4500", "ram(GB)": 4, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 20, "price": 1299},
    {"model_name": "Dell Inspiron 15-Entry", "brand": "Dell", "processor_name": "Ryzen 3-5425U", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 50, "price": 2199},
    {"model_name": "Acer Swift 3-Value", "brand": "Acer", "processor_name": "Ryzen 5-5500U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 66, "price": 2699},
    {"model_name": "HP Pavilion 15-F", "brand": "HP", "processor_name": "Ryzen 7-5700U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 77, "price": 3399},
    {"model_name": "Lenovo IdeaPad 3-F", "brand": "Lenovo", "processor_name": "Core i5-1235U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 73, "price": 2999},
    {"model_name": "Asus Vivobook 14 OLED", "brand": "Asus", "processor_name": "Core i5-1240P", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 76, "price": 3499},
    {"model_name": "Dell Inspiron 14-Office", "brand": "Dell", "processor_name": "Core i5-1335U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 75, "price": 3699},
    {"model_name": "Acer Swift Edge", "brand": "Acer", "processor_name": "Ryzen 7-6850U", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 86, "price": 4399},
    {"model_name": "MSI Modern 15-High", "brand": "MSI", "processor_name": "Core i7-1255U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 79, "price": 3599},
    {"model_name": "Lenovo ThinkPad L15", "brand": "Lenovo", "processor_name": "Core i7-1255U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 81, "price": 4299},
    {"model_name": "HP ProBook 445 G9", "brand": "HP", "processor_name": "Ryzen 5-5625U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 73, "price": 3899},
    {"model_name": "Asus TUF Gaming F15", "brand": "Asus", "processor_name": "Core i5-12500H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 78, "price": 3999},
    {"model_name": "Dell Latitude 3440", "brand": "Dell", "processor_name": "Core i5-1335U", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 72, "price": 3750},
    {"model_name": "Acer Aspire 5-Pro", "brand": "Acer", "processor_name": "Core i7-1255U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 79, "price": 3499},
    {"model_name": "MSI Thin GF63-i7", "brand": "MSI", "processor_name": "Core i7-12650H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 83, "price": 4199},
    {"model_name": "Lenovo IdeaPad Slim 5i", "brand": "Lenovo", "processor_name": "Core i7-1360P", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 85, "price": 4350},
    {"model_name": "HP Victus 16-i5", "brand": "HP", "processor_name": "Core i5-12500H", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 79, "price": 3999},
    {"model_name": "Asus ROG Strix G16", "brand": "Asus", "processor_name": "Core i7-13650HX", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 90, "price": 5499},
    {"model_name": "Dell Inspiron 16 Pro", "brand": "Dell", "processor_name": "Core i7-1360P", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 84, "price": 4599},
    {"model_name": "Acer Predator Helios Neo", "brand": "Acer", "processor_name": "Core i7-13700HX", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 93, "price": 5999},
    {"model_name": "Lenovo Legion Slim 5", "brand": "Lenovo", "processor_name": "Ryzen 7-7840HS", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 89, "price": 4899},
    {"model_name": "HP Envy x360-i7", "brand": "HP", "processor_name": "Core i7-1355U", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 82, "price": 4599},
    {"model_name": "Asus ZenBook S13 OLED", "brand": "Asus", "processor_name": "Ryzen 7-7840U", "ram(GB)": 16, "ssd(GB)": 1000, "Hard Disk(GB)": 0, "spec_score": 88, "price": 4999},
    {"model_name": "MacBook Pro M2-BaseSpec", "brand": "Apple", "processor_name": "Apple M2", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 89, "price": 5699},
    {"model_name": "Surface Pro 9", "brand": "Microsoft", "processor_name": "Core i5-1235U", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 74, "price": 4699},
    {"model_name": "Dynabook Satellite Pro", "brand": "Dynabook", "processor_name": "Core i5-1135G7", "ram(GB)": 8, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 66, "price": 2750},
    {"model_name": "Vaio SX14", "brand": "Vaio", "processor_name": "Core i7-1260P", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 83, "price": 5999},
    {"model_name": "LG Gram 14", "brand": "LG", "processor_name": "Core i5-1240P", "ram(GB)": 16, "ssd(GB)": 512, "Hard Disk(GB)": 0, "spec_score": 78, "price": 4499},
    {"model_name": "Samsung Galaxy Book2", "brand": "Samsung", "processor_name": "Core i5-1235U", "ram(GB)": 8, "ssd(GB)": 256, "Hard Disk(GB)": 0, "spec_score": 70, "price": 3299}
]

df = pd.DataFrame(manual_data)

# ==========================================
# 2. GA HYPERPARAMETERS CONFIGURATION
# ==========================================
BUDGET = 1500         
SCALING_FACTOR = 200   
POP_SIZE = 25          # Lean pool to facilitate step-by-step evolution
GENERATIONS = 50       
CROSSOVER_RATE = 0.85  
MUTATION_RATE = 0.25   # Mutation allows exploration through the 150 indices
TOURNAMENT_SIZE = 3    

DATASET_SIZE = len(df)

# ==========================================
# 3. CORE GA OPERATORS
# ==========================================
def calculate_fitness(chromosome):
    row = df.iloc[chromosome]
    performance = row['spec_score']
    price = row['price']
    
    if price > BUDGET:
        return performance - ((price - BUDGET) / SCALING_FACTOR) - 50.0
    
    if price >= 4000:
        tier_penalty = (BUDGET - price) / 100.0
    elif price >= 3000:
        tier_penalty = (BUDGET - price) / 50.0 + 5.0
    else:
        tier_penalty = (BUDGET - price) / 25.0 + 15.0
        
    return performance - tier_penalty

def initialize_population():
    return np.random.randint(0, DATASET_SIZE, size=POP_SIZE).tolist()

def tournament_selection(population, fitness_scores):
    selected_indices = np.random.choice(len(population), TOURNAMENT_SIZE, replace=False)
    best_idx = max(selected_indices, key=lambda idx: fitness_scores[idx])
    return population[best_idx]

def crossover(parent1, parent2):
    if np.random.rand() < CROSSOVER_RATE:
        return parent2, parent1
    return parent1, parent2

def mutate(chromosome):
    if np.random.rand() < MUTATION_RATE:
        return np.random.randint(0, DATASET_SIZE)
    return chromosome

# ==========================================
# 4. EVOLUTIONARY SIMULATION LOOP
# ==========================================
def run_genetic_algorithm():
    population = initialize_population()
    
    best_fitness_history = []
    avg_fitness_history = []
    
    best_overall_chrom = None
    best_overall_fitness = float('-inf')
    optimal_generation = 1
    
    print("-" * 80)
    print(f"{'Generation':<12}{'Best Fitness':<16}{'Avg Fitness':<16}{'Best Laptop Model':<22}{'Price (RM)':<10}")
    print("-" * 80)
    
    for gen in range(1, GENERATIONS + 1):
        fitness_scores = [calculate_fitness(ind) for ind in population]
        
        current_best_idx = np.argmax(fitness_scores)
        current_best_fitness = fitness_scores[current_best_idx]
        current_avg_fitness = np.mean(fitness_scores)
        
        best_row = df.iloc[population[current_best_idx]]
        current_best_model = best_row['model_name']
        current_best_price = best_row['price']
        
        best_fitness_history.append(current_best_fitness)
        avg_fitness_history.append(current_avg_fitness)
        
        if current_best_fitness > best_overall_fitness:
            best_overall_fitness = current_best_fitness
            best_overall_chrom = population[current_best_idx]
            optimal_generation = gen
            
        print(f"Gen {gen:<8}{current_best_fitness:<16.2f}{current_avg_fitness:<16.2f}{current_best_model:<22}RM {current_best_price:<10}")
        
        next_generation = []
        while len(next_generation) < POP_SIZE:
            p1 = tournament_selection(population, fitness_scores)
            p2 = tournament_selection(population, fitness_scores)
            
            c1, c2 = crossover(p1, p2)
            c1 = mutate(c1)
            c2 = mutate(c2)
            next_generation.extend([c1, c2])
            
        population = next_generation[:POP_SIZE]
        
    print("-" * 80)
    
    # ==========================================
    # 5. FINAL RESULTS SUMMARY DISPLAY
    # ==========================================
    optimal_laptop = df.iloc[best_overall_chrom]
    print("\n" + "="*20 + " OPTIMIZED GA SELECTION " + "="*20)
    print(f"Model Name            : {optimal_laptop['model_name']}")
    print(f"Brand                 : {optimal_laptop['brand']}")
    print(f"Processor             : {optimal_laptop['processor_name']}")
    print(f"RAM Configuration     : {optimal_laptop['ram(GB)']} GB")
    print(f"Storage System        : SSD {optimal_laptop['ssd(GB)']} GB | HDD {optimal_laptop['Hard Disk(GB)']} GB")
    print(f"Spec Score (Perf)     : {optimal_laptop['spec_score']}")
    print(f"Retail Price          : RM {optimal_laptop['price']}")
    print(f"Final GA Fitness      : {best_overall_fitness:.2f}")
    print(f"Optimal Generation At : Generation {optimal_generation}")
    print("=" * 64)
    
    # ==========================================
    # 6. PERFORMANCE CONVERGENCE VISUALIZATION
    # ==========================================
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, GENERATIONS + 1), best_fitness_history, label='Best Fitness Score', color='teal', linewidth=2)
    plt.plot(range(1, GENERATIONS + 1), avg_fitness_history, label='Average Fitness Score', color='orange', linestyle='--')
    plt.axvline(x=optimal_generation, color='red', linestyle=':', alpha=0.7, label=f'Optimal Found (Gen {optimal_generation})')
    
    plt.title('Genetic Algorithm Convergence Profile\n(150 Fully Hardcoded Data Elements)', fontsize=12, fontweight='bold')
    plt.xlabel('Generational Progress Iteration (G)', fontsize=10)
    plt.ylabel('Evaluated Fitness Score (F)', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    run_genetic_algorithm()