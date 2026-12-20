import re
import unicodedata
from difflib import SequenceMatcher
import streamlit as st
from PIL import Image, ImageOps, ImageFilter
import pytesseract

ALIASES = {
    "Вода": ["aqua", "water", "aqua / water"],
    "Глицерин": ["glycerin", "glycerol"],
    "Лауретсульфат натрия": ["sodium laureth sulfate", "sles"],
    "Лаурилсульфат натрия": ["sodium lauryl sulfate", "sls"],
    "Лаурилсульфат аммония": ["ammonium lauryl sulfate", "als"],
    "Ксиленсульфонат натрия": ["sodium xylenesulfonate"],
    "Цитрат натрия": ["sodium citrate"],
    "Кокамидопропилбетаин": ["cocamidopropyl betaine"],
    "Коко-глюкозид": ["coco-glucoside", "coco glucoside"],
    "Децилглюкозид": ["decyl glucoside"],
    "Кокамид ДЭА": ["cocamide dea"],
    "Кокамид МЕА": ["cocamide mea"],
    "Гликоль дистеарат": ["glycol distearate"],
    "Диметиконол": ["dimethiconol"],
    "Диметикон": ["dimethicone"],
    "ТЭА-додецилбензолсульфонат": ["tea-dodecylbenzenesulfonate", "tea dodecylbenzenesulfonate"],
    "Тридецет-10": ["trideceth-10", "trideceth 10"],
    "Тридецет-6": ["trideceth-6", "trideceth 6"],
    "Тридецет-3": ["trideceth-3", "trideceth 3"],
    "Салицилат натрия": ["sodium salicylate"],
    "Салициловая кислота": ["salicylic acid"],
    "Токоферилацетат": ["tocopheryl acetate"],
    "Токоферол": ["tocopherol"],
    "Уксусная кислота": ["acetic acid"],
    "Пантенол": ["panthenol", "d-panthenol"],
    "Феноксиэтанол": ["phenoxyethanol"],
    "Отдушка": ["parfum", "fragrance", "aroma"],
    "Лимонен": ["limonene"],
    "Линалоол": ["linalool"],
    "Гексилциннамаль": ["hexyl cinnamal"],
    "Бензилсалицилат": ["benzyl salicylate"],
    "Кумарин": ["coumarin"],
    "Цитронеллол": ["citronellol"],
    "Гераниол": ["geraniol"],
    "Ниацинамид": ["niacinamide"],
    "Гиалуронат натрия": ["sodium hyaluronate"],
    "Аллантоин": ["allantoin"],
    "Метилизотиазолинон": ["methylisothiazolinone"],
    "Метилхлороизотиазолинон": ["methylchloroisothiazolinone"],
    "Лимонная кислота": ["citric acid"],
    "Пропиленгликоль": ["propylene glycol"],
    "Бензоат натрия": ["sodium benzoate"],
    "Сорбат калия": ["potassium sorbate"],
    "Каприлик/каприновый триглицерид": ["caprylic/capric triglyceride"],
    "Ретинол": ["retinol"],
    "Диоксид титана": ["titanium dioxide", "ci 77891"],
    "Динатрия ЭДТА": ["disodium edta"],
    "Тетранатрия ЭДТА": ["tetrasodium edta"],
    "Хлорид натрия": ["sodium chloride"],
    "Гидроксид натрия": ["sodium hydroxide"],
    "Поликватерниум-10": ["polyquaternium-10"],
    "Поликватерниум-7": ["polyquaternium-7"],
    "Гуар гидроксипропилтримониум хлорид": ["guar hydroxypropyltrimonium chloride"],
    "Пироктон оламин": ["piroctone olamine"],
    "Бензиловый спирт": ["benzyl alcohol"],
    "Синий краситель CI 42090": ["ci 42090", "blue 1"],
    "Красный краситель 33": ["ci 17200", "red 33"],
    "Краситель CI 19140": ["ci 19140", "yellow 5"],
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold().replace("ё", "е")
    s = re.sub(r"[^a-zа-я0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def risk_group(status: str) -> str:
    s = status.casefold()
    if any(x in s for x in ["аллерг", "плохой", "раздраж", "спорный", "осторожно"]):
        return "требует внимания"
    if "средний" in s:
        return "нейтральный/средний"
    if "хороший" in s:
        return "без отметки о риске в исходном списке"
    return "нейтральный/средний"


@st.cache_data
def load_database(filepath: str = "components.txt"):
    db = {}
    current_category = "Общая категория"
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "—" not in line:
                current_category = line
                continue
            parts = [p.strip() for p in line.split("—")]
            if len(parts) >= 3:
                name, status, desc = parts[0], parts[1], parts[2]
                url = parts[3] if len(parts) > 3 else ""
                key = name.casefold()
                if key not in db:
                    db[key] = {
                        "name": name,
                        "category": current_category,
                        "source_categories": [current_category],
                        "status": status,
                        "description": desc,
                        "url": url,
                        "risk_group": risk_group(status),
                    }
                else:
                    if current_category not in db[key]["source_categories"]:
                        db[key]["source_categories"].append(current_category)

    search_index = {}
    for key, rec in db.items():
        for variant in rec["name"].split("/"):
            search_index[norm(variant)] = key
        if rec["name"] in ALIASES:
            for alias in ALIASES[rec["name"]]:
                search_index[norm(alias)] = key

    return db, search_index


def preprocess_image(im: Image.Image) -> Image.Image:
    im = ImageOps.exif_transpose(im)
    g = ImageOps.grayscale(im)
    g = ImageOps.autocontrast(g, cutoff=2)
    g = g.resize((g.width * 2, g.height * 2), Image.Resampling.LANCZOS)
    g = g.filter(ImageFilter.SHARPEN)
    return g


def run_ocr(im: Image.Image) -> str:
    processed = preprocess_image(im)
    return pytesseract.image_to_string(processed, lang="rus+eng", config="--oem 1 --psm 6")


def split_components(text: str) -> list[str]:
    text = re.sub(
        r"^.*?(INGREDIENTS|СОСТАВ|COCTAB|ҚҰРАМЫ|TƏRKİBİ|TARKIBI)[^:\n]*:\s*",
        "",
        text,
        flags=re.I | re.S,
    )
    text = re.split(
        r"\b(Импортер|Импортёр|Изготовитель|Произведено|Срок годности|Объем|Объём|Поставщик)\b",
        text,
        maxsplit=1,
        flags=re.I,
    )[0]
    text = text.replace("\n", " ")
    parts = re.split(r"\s*,\s*|\s*;\s*|\s+-\s+", text)
    return [p.strip(" .:;-") for p in parts if len(p.strip()) >= 2]


def match_components(parts: list[str], db: dict, search_index: dict):
    matches = []
    unknown = []
    seen_keys = set()

    for p in parts:
        n = norm(p)
        if not n:
            continue
        candidates = [n]
        tokens = n.split()
        if len(tokens) > 4:
            candidates += [" ".join(tokens[-4:]), " ".join(tokens[-3:]), " ".join(tokens[-2:])]

        best_key = None
        best_score = 0.0

        for c in candidates:
            if c in search_index:
                best_key = search_index[c]
                best_score = 1.0
                break
            for alias_norm, db_key in search_index.items():
                score = SequenceMatcher(None, c, alias_norm).ratio()
                if score > best_score:
                    best_score = score
                    best_key = db_key

        if best_key and best_score >= 0.74:
            if best_key not in seen_keys:
                seen_keys.add(best_key)
                rec = db[best_key].copy()
                rec["recognized"] = p
                rec["score"] = round(best_score, 3)
                matches.append(rec)
        else:
            unknown.append(p)

    return matches, unknown


st.set_page_config(page_title="Анализ состава шампуней", layout="centered")

st.title("Анализ состава средств для мытья головы")
st.caption("Прототип приложения для распознавания и справочного пояснения компонентов (ГБОУ Школа № 1581)")

db, search_index = load_database("components.txt")

tab_photo, tab_text = st.tabs(["Сфотографировать / Загрузить фото", "Вставить текст состава"])

raw_text = ""

with tab_photo:
    source_choice = st.radio("Источник изображения:", ["Загрузить файл", "Сделать фото камерой"], horizontal=True)
    if source_choice == "Загрузить файл":
        img_file = st.file_uploader(
            "Выберите фото этикетки (обрежьте область состава для точности)",
            type=["jpg", "jpeg", "png"],
        )
    else:
        img_file = st.camera_input("Наведите камеру на состав шампуня")

    if img_file is not None:
        image = Image.open(img_file)
        st.image(image, caption="Загруженное изображение", use_container_width=True)
        with st.spinner("Выполняется предобработка и OCR-распознавание..."):
            raw_text = run_ocr(image)

with tab_text:
    sample = "Вода, лауретсульфат натрия, кокамидопропилбетаин, глицерин, салициловая кислота, метилизотиазолинон, отдушка, лимонен"
    raw_text_input = st.text_area("Введите или вставьте перечень ингредиентов:", value=sample, height=120)
    if st.button("Проанализировать текст"):
        raw_text = raw_text_input

if raw_text:
    st.divider()
    with st.expander("Промежуточный OCR-текст (для проверки точности чтения)", expanded=False):
        st.code(raw_text)

    parts = split_components(raw_text)
    matches, unknown = match_components(parts, db, search_index)

    attention_items = [m for m in matches if m["risk_group"] == "требует внимания"]
    neutral_items = [m for m in matches if m["risk_group"] == "нейтральный/средний"]
    safe_items = [m for m in matches if m["risk_group"] == "без отметки о риске в исходном списке"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Найдено в базе", len(matches))
    col2.metric("Требует внимания", len(attention_items))
    col3.metric("Не найдено в базе", len(unknown))

    if attention_items:
        st.subheader("Компоненты, требующие внимания")
        for item in attention_items:
            with st.container(border=True):
                st.markdown(f"**{item['name']}** *(распознано: `{item['recognized']}`, сходство: {item['score']})*")
                st.markdown(f"• **Категория:** {', '.join(item['source_categories'])}")
                st.markdown(f"• **Отметка справочника:** `{item['status']}`")
                st.markdown(f"• **Пояснение:** {item['description']}")
                if item["url"]:
                    st.markdown(f"[Источник в справочнике]({item['url']})")

    if neutral_items:
