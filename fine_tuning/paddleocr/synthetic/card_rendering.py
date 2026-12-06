# This file defines
# how synthetic names, addresses, and ID numbers are generated and where each
# field is placed on the card template. It draws the text and returns the
# rendered card along with each field's coordinates and expected text.

from datetime import date, timedelta
from functools import lru_cache
from io import BytesIO
from math import exp
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent

TEMPLATE_PATH = BASE / "templates" / "front.png"

FONT_PATH = BASE / "fonts" / "Arabic.ttf"

NUM_SAMPLES = 1000

SEED = 42

IMAGE_SIZE = (1000, 630)

FIELDS = {
    "first_name": (300, 920, 210, 40),
    "remaining_name": (300, 920, 250, 40),
    "address": (300, 920, 350, 36),
    "date_of_birth": (12, 200, 500, 30),
    "national_id": (380, 920, 500, 44),
    "serial_number": (12, 260, 580, 38),
    "sample_mark": (650, 980, 590, 24),
}

STATIC_LABELS = []

ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

GIVEN_NAMES = [
    "محمد", "أحمد", "محمود", "مصطفى", "علي", "حسن", "حسين", "عمر",
    "يوسف", "إبراهيم", "إسماعيل", "خالد", "طارق", "ياسر", "سامح",
    "شريف", "هشام", "وليد", "كريم", "أمير", "عمرو", "زياد", "آدم",
    "مالك", "يحيى", "حمزة", "أنس", "معاذ", "مروان", "سليم", "رامي",
    "مازن", "حازم", "تميم", "أدهم", "آسر", "باسل", "هيثم", "حاتم",
    "عبد الله", "عبد الرحمن", "عبد العزيز", "عبد الملك", "صلاح الدين",
    "مريم", "فاطمة", "سارة", "نور", "ملك", "ياسمين", "آية", "منة",
    "هدى", "ندى", "ريم", "رانيا", "دينا", "إيمان", "شيماء", "إسراء",
    "أسماء", "هاجر", "أميرة", "بسمة", "رحمة", "نهى", "سلمى",
    "رنا", "جنى", "جودي", "ليلى", "لارا", "فرح", "هنا", "حبيبة",
    "روان", "رتيل", "شهد", "زينب", "خديجة", "عائشة", "رقية",
    "زينب", "شهد", "سندس", "ميرنا", "نيرمين", "نجلاء", "نور الهدى",
]

FAMILY_PARTS = [
    "محمد", "أحمد", "محمود", "إبراهيم", "يوسف", "حسن", "حسين", "علي",
    "حمدي", "فهمي", "رشدي", "رمزي", "فتحي", "سعد", "سعيد", "مسعود",
    "سليم", "سليمان", "سلمان", "عثمان", "عمران", "رضوان", "صفوان",
    "شعبان", "رمضان", "عطية", "عوض", "عويس", "خليل", "جلال",
    "جمال", "كمال", "نبيل", "فؤاد", "فريد", "وحيد", "سمير", "بشير",
    "نصر", "ناصر", "منصور", "مرسي", "متولي", "عفيفي", "حجازي",
    "بدوي", "نجار", "حكيم", "عابد", "صابر", "صالح", "أمين", "ربيع",
    "رفعت", "شوكت", "مدحت", "طلعت", "ثروت", "بهجت", "رجب", "يونس",
    "يونان", "جرجس", "مينا", "جابر", "هاشم", "لطفي", "شوقي", "صبري",
    "عبد الله", "عبد الرحمن", "عبد العزيز", "عبد الرحيم", "عبد الكريم",
    "عبد الحميد", "عبد الغني", "عبد الحكيم", "عبد الوهاب", "عبد المنعم",
    "أبو زيد", "أبو النصر", "أبو العلا", "أبو الفتوح",
]

STREETS = [
    "النور", "السلام", "التعاون", "النخيل", "الزهور", "الصفاء",
    "الأمل", "الوفاء", "الكرامة", "النهضة", "الوحدة", "الحرية",
    "التحرير", "الجمهورية", "الجلاء", "النصر", "العروبة", "المستقبل",
    "الربيع", "الروضة", "الواحة", "الفردوس", "البستان", "الياسمين",
    "الريحان", "الأقحوان", "الفل", "الورد", "اللوتس", "الزمرد",
    "الشروق", "الفجر", "المنارة", "الشمس", "القمر", "النجوم",
    "البحر", "النيل", "الكورنيش", "الميناء", "المحطة", "السوق",
    "المكتبة", "المدرسة", "المتحف", "الجامعة", "النادي", "الحديقة",
    "الحدائق الجديدة", "زهور الربيع", "روض النخيل", "نسيم البحر",
    "روضة الياسمين", "وادي النور", "عين الصفاء", "جزيرة الورد",
    "طلعة الفجر", "زهرة اللوتس", "بستان الروضة", "منارة المستقبل",
    "طريق الميناء القديم", "سوق الحرف اليدوية", "حديقة النخيل الكبرى",
    "مكتبة دار العلوم", "ميدان التعاون الجديد", "ممشى ضفاف النيل",
    "الطريق الزراعي", "الطريق الساحلي", "الحديقة الشرقية",
]

DISTRICTS = [
    "حي النور", "حي الربيع", "حي الزهور", "حي الروضة",
    "حي الصفاء", "حي الواحة", "حي النخيل", "حي الياسمين",
    "حي المستقبل", "حي الشروق", "حي الأمل", "حي النهضة",
    "حي التعاون", "حي السلام", "حي البستان", "حي المنارة",
    "الحي الأول", "الحي الثاني", "الحي الثالث", "الحي الرابع",
    "الحي الخامس", "الحي السادس", "الحي السابع", "الحي الثامن",
    "القطاع الشرقي", "القطاع الغربي", "المنطقة الوسطى",
    "المجاورة الأولى", "المجاورة الثانية", "المجاورة الثالثة",
    "امتداد حي النخيل", "امتداد حي الزهور",
    "منطقة الحدائق الجديدة", "منطقة مساكن الروضة",
]

CITIES = [
    "القاهرة", "الجيزة", "الإسكندرية", "المنصورة", "طنطا", "أسوان",
    "الأقصر", "قنا", "سوهاج", "أسيوط", "المنيا", "بني سويف",
    "الفيوم", "بنها", "شبين الكوم", "منوف", "أشمون", "السادات",
    "قويسنا", "تلا", "الباجور", "كفر الشيخ", "دسوق", "دمنهور",
    "رشيد", "إدكو", "الزقازيق", "بلبيس", "أبو كبير", "ميت غمر",
    "طلخا", "المحلة الكبرى", "زفتى", "كفر الزيات", "دمياط",
    "رأس البر", "بورسعيد", "الإسماعيلية", "السويس", "العريش",
    "مرسى مطروح", "الغردقة", "سفاجا", "القصير", "الطور",
    "القناطر الخيرية", "مدينة بدر", "مدينة الشروق",
    "مدينة العبور", "العاشر من رمضان", "السادس من أكتوبر",
]

def arabic_digits(value):
    return str(value).translate(ARABIC_DIGITS)

def make_content_plan(rng):
    if NUM_SAMPLES == 10:
        # Preview only. The first card still shows the long example.
        return iter([3, 4, 5] * 4), iter([1, 2] * 5)

    name_parts = [3] * 198 + [4] * 594 + [5] * 198
    address_lines = [1] * 637 + [2] * 343

    rng.shuffle(name_parts)
    rng.shuffle(address_lines)

    return iter(name_parts), iter(address_lines)

def generate_person(index, missing_field, test_id, rng, name_parts, address_lines):
    first_name = rng.choice(GIVEN_NAMES)
    remaining_name = " ".join(rng.sample(FAMILY_PARTS, name_parts - 1))

    address = (
        f"{arabic_digits(rng.randint(1, 240))} شارع "
        f"{rng.choice(STREETS)}، {rng.choice(CITIES)}"
    )
    if address_lines == 2:
        apartment = arabic_digits(rng.randint(1, 40))
        address += f"\n{rng.choice(DISTRICTS)}، شقة {apartment}"

    if NUM_SAMPLES == 10 and index == 1:
        first_name = "عبد الرحمن"
        remaining_name = "إبراهيم محمود عبد الله منصور"
        address = "١٢ شارع الحدائق الجديدة، الإسكندرية\nحي الزهور، شقة ٢١"

    # Keep the existing birth date generation and person dictionary here.
    start_date = date(1950, 1, 1)
    end_date = date(2005, 12, 31)
    birth_date = start_date + timedelta(
        days=rng.randint(0, (end_date - start_date).days)
    )

    person = {
        "first_name": first_name,
        "remaining_name": remaining_name,
        "full_name": f"{first_name} {remaining_name}",
        "address": address,
        "date_of_birth": arabic_digits(
            f"{birth_date.day}/{birth_date.month}/{birth_date.year}"
        ),
        # A leading zero marks this as a synthetic-only identifier.
        "national_id": arabic_digits(f"0{test_id:013d}"),
        "serial_number": "NOT VALID",
        "sample_mark": "عينة تدريبية",
        "missing_field": missing_field,
    }

    if missing_field:
        person[missing_field] = ""

    if missing_field == "full_name":
        person["first_name"] = ""
        person["remaining_name"] = ""

    return person

@lru_cache(maxsize=None)
def get_font(size):
    return ImageFont.truetype(
        str(FONT_PATH),
        size,
        layout_engine=ImageFont.Layout.RAQM,
    )

def get_style(field, size):
    direction = "ltr" if field == "serial_number" else "rtl"
    return {
        "font": get_font(size),
        "anchor": "rt",
        "direction": direction,
        "language": "en" if direction == "ltr" else "ar",
    }

def draw_field(draw, field, value, filename):
    if not value:
        return []

    left_limit, right_edge, top, font_size = FIELDS[field]
    width, height = IMAGE_SIZE
    style = get_style(field, font_size)
    line_spacing = round(font_size * 1.2)
    annotations = []

    for line_index, line in enumerate(value.splitlines()):
        if not line.strip():
            continue

        position = (right_edge, top + line_index * line_spacing)
        left, upper, right, lower = draw.textbbox(position, line, **style)

        if not (
            0 <= left_limit <= left < right <= width
            and 0 <= upper < lower <= height
        ):
            raise ValueError(
                f"{filename}: {field}, line {line_index + 1}, "
                f"does not fit at font size {font_size}. "
                "Shorten the text or adjust the field in FIELDS."
            )

        draw.text(position, line, fill=(0, 0, 0), **style)
        annotations.append({
            "field": field,
            "transcription": line,
            "points": [
                [left, upper],
                [right, upper],
                [right, lower],
                [left, lower],
            ],
        })

    return annotations

def render_front(template, person, filename):
    image = template.copy()
    draw = ImageDraw.Draw(image)
    annotations = list(STATIC_LABELS)

    for field in FIELDS:
        annotations.extend(draw_field(draw, field, person[field], filename))

    return image, annotations

def add_camera_noise(image, sigma, rng):
    # Center the noise at 128, then subtract 128 when adding it.
    # Use the seeded generator so the noise is reproducible.
    values = range(256)
    weights = [exp(-0.5 * ((value - 128) / sigma) ** 2) for value in values]
    pixels = bytes(rng.choices(values, weights=weights, k=image.width * image.height))
    noise = Image.frombytes("L", image.size, pixels).convert("RGB")
    return ImageChops.add(image, noise, offset=-128)

def add_jpeg_artifacts(image, quality):
    with BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")
