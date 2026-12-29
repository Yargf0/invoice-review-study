"""Render one synthetic invoice per ID. No external documents or font redistribution."""
import csv
import hashlib
import io
import json
import os
import random
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from PIL import Image, ImageDraw, ImageFont

C = json.loads((Path(__file__).resolve().parents[2] / "design.json").read_text(encoding="utf-8-sig"))
FONTS = Path(os.environ.get("FONT_DIR", "C:/Windows/Fonts"))
FIELDS = C["fields"] + C["items"]


def money(n):
    return f"{n//100}.{n%100:02d}"


def generate(ids, seed, mark):
    rng = random.Random(seed)
    assert len(set(ids)) == C["originals"]
    font = lambda name, size: ImageFont.truetype(str(FONTS / name), size)
    head, small, bold = font("arial.ttf", 31), font("arial.ttf", 17), font("arial.ttf", 21)
    fonts = [font(n, 23) for n in C["fonts"]]
    groups = [(i, s, j % 2) for i in range(len(fonts)) for s in C["scales"]
              for j in range(len(ids) // (len(fonts) * len(C["scales"])))]
    rng.shuffle(groups)
    assert len(groups) == len(ids)
    with open("gold.csv","w",encoding="utf-8",newline="") as g, open("regions.csv","w",encoding="utf-8",newline="") as r, ZipFile("pages.zip","w") as archive:
        w, regions = csv.writer(g,lineterminator="\n"), csv.writer(r,lineterminator="\n")
        w.writerow(["id","font","scale","layout",*FIELDS,"sha256"])
        regions.writerow(["id","field","left","top","right","bottom"])
        for idx,(number,(face,scale,layout)) in enumerate(zip(ids,groups)):
            key = f"s{idx:04d}"
            dt = (date(2024,1,1)+timedelta(days=rng.randrange(1000))).strftime("%d.%m.%Y")
            qty = [rng.randint(1,9) for _ in range(3)]
            prices = [rng.randint(3000,350000) for _ in qty]
            items = [q*p for q,p in zip(qty, prices)]
            net = sum(items)
            rate = rng.choice([5,10,20])
            tax = (net*rate+50)//100
            values = [str(number),dt,*map(money,[net,tax,net+tax,*items])]
            im = Image.new("L",(760,904),255)
            pen = ImageDraw.Draw(im)
            def label(x,y,t,f=small,fill=46,anchor="lm"):
                pen.text((x,y),t,font=f,fill=fill,anchor=anchor)
            def box(k,x,y):
                label(x,y,values[k].replace(".",mark) if k>=2 else values[k],fonts[face],rng.randint(18,73),"rm")
                regions.writerow([key,FIELDS[k],x-160,y-18,x+7,y+18])
            pen.rectangle((0,0,759,9),fill=45)
            label(41,61,"СЧЁТ НА ОПЛАТУ",head)
            label(716,60,"ТЕСТОВЫЙ ДОКУМЕНТ",small,99,"rm")
            pen.line((40,98,720,98),fill=135)
            label(42,141,"Номер",bold)
            label(409,141,"Дата",bold)
            box(0,320,141)
            box(1,705,141)
            label(42,206,f"Поставщик     Тестовая компания {rng.randrange(100,999)}")
            label(42,244,f"Покупатель    Учебная организация {rng.randrange(100,999)}")
            y0=328+layout*42
            pen.rectangle((40,y0-23,720,y0+22),fill=230)
            for x,t in [(50,"Позиция"),(270,"Кол-во"),(391,"Цена, руб."),(568,"Сумма, руб.")]:
                label(x,y0,t)
            for k,product in enumerate(["Бумага А4","Папка архивная","Набор маркеров"]):
                y=y0+55+k*60
                label(50,y,product)
                label(296,y,str(qty[k]),bold)
                label(506,y,money(prices[k]).replace(".",mark),fonts[face],38,"rm")
                box(5+k,704,y)
                pen.line((40,y+30,720,y+30),fill=202)
            for k,t in enumerate(["Без НДС",f"НДС {rate}%","К оплате"]):
                y=y0+253+59*k
                x=704-layout*230
                label(x-328,y,t,bold)
                box(2+k,x,y)
            pen.line((40,796,720,796),fill=140)
            label(40,834,"Суммы указаны в рублях. Документ создан для проверки распознавания.")
            label(40,867,"Не является основанием для платежа.",small,99)
            small_im=im.resize(tuple(round(i*scale) for i in im.size),Image.Resampling.BOX)
            im=small_im.resize(im.size,Image.Resampling.BICUBIC)
            buf=io.BytesIO()
            im.save(buf,format="JPEG",quality=C["quality"])
            data=buf.getvalue()
            archive.writestr(ZipInfo(key+".jpg"),data)
            w.writerow([key,C["fonts"][face],scale,layout,*values,hashlib.sha256(data).hexdigest()])
