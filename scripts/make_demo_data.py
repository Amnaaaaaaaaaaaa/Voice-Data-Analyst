"""
Generate a small SYNTHETIC dataset with exactly the Olist table layout (same tables, same column names,
same quirks: Portuguese category names + an English translation table, a few missing translations, spelling
variants of city names, NULL categories). It exists so the project can be developed and tested without
downloading anything. For the demo use the real data: scripts/load_olist.py.

    python scripts/make_demo_data.py            # writes data/demo/csv/*.csv and data/demo/olist_demo.sqlite
"""
import csv
import math
import random
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from olist_common import OLIST, load_csv_dir  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data" / "demo"

CITIES = [  # city, state, weight
    ("sao paulo", "SP", 24), ("rio de janeiro", "RJ", 12), ("belo horizonte", "MG", 6), ("brasilia", "DF", 5),
    ("curitiba", "PR", 5), ("campinas", "SP", 4), ("porto alegre", "RS", 4), ("salvador", "BA", 4),
    ("guarulhos", "SP", 3), ("sao bernardo do campo", "SP", 2), ("niteroi", "RJ", 2), ("santos", "SP", 2),
    ("fortaleza", "CE", 3), ("recife", "PE", 3), ("goiania", "GO", 2), ("manaus", "AM", 1), ("belem", "PA", 2),
    ("florianopolis", "SC", 2), ("vitoria", "ES", 2), ("londrina", "PR", 1), ("uberlandia", "MG", 1),
    ("joinville", "SC", 1), ("natal", "RN", 1), ("sao jose dos campos", "SP", 2), ("ribeirao preto", "SP", 2),
    ("curitibanos", "SC", 1), ("santo andre", "SP", 2), ("osasco", "SP", 2), ("juiz de fora", "MG", 1),
]
CATEGORIES = [  # portuguese, english, weight, mean price
    ("beleza_saude", "health_beauty", 10, 130), ("relogios_presentes", "watches_gifts", 6, 200),
    ("cama_mesa_banho", "bed_bath_table", 11, 93), ("esporte_lazer", "sports_leisure", 9, 114),
    ("informatica_acessorios", "computers_accessories", 8, 116), ("moveis_decoracao", "furniture_decor", 9, 87),
    ("utilidades_domesticas", "housewares", 7, 90), ("automotivo", "auto", 4, 139), ("brinquedos", "toys", 4, 112),
    ("telefonia", "telephony", 4, 71), ("perfumaria", "perfumery", 3, 94), ("ferramentas_jardim", "garden_tools", 4, 111),
    ("eletronicos", "electronics", 3, 57), ("cool_stuff", "cool_stuff", 3, 167), ("papelaria", "stationery", 2, 93),
    ("livros_tecnicos", "books_technical", 1, 65), ("pet_shop", "pet_shop", 2, 105), ("bebes", "baby", 3, 112),
    ("fashion_bolsas_e_acessorios", "fashion_bags_accessories", 2, 90), ("consoles_games", "consoles_games", 1, 138),
    ("malas_acessorios", "luggage_accessories", 1, 130), ("instrumentos_musicais", "musical_instruments", 1, 180),
    ("alimentos", "food", 1, 52), ("artes", "art", 1, 115), ("eletrodomesticos", "home_appliances", 1, 190),
    ("pc_gamer", None, 0.3, 120),  # no translation, like the real data
    ("portateis_cozinha_e_preparadores_de_alimentos", None, 0.2, 310),
]
SELLER_CITY_VARIANTS = {"sao paulo": ["sao paulo", "sao paulo", "são paulo", "sp", "sao paulo - sp"], "rio de janeiro": ["rio de janeiro", "rio de janeiro", "rj"]}
PAY = [("credit_card", 74), ("boleto", 19), ("voucher", 5), ("debit_card", 1.5), ("not_defined", 0.01)]
STATUS = [("delivered", 96.5), ("shipped", 1.1), ("canceled", 0.6), ("unavailable", 0.6), ("invoiced", 0.3), ("processing", 0.3), ("created", 0.05), ("approved", 0.05)]


def pick(rng, pairs):
    total = sum(w for *_, w in pairs)
    r = rng.random() * total
    for item in pairs:
        r -= item[-1]
        if r <= 0:
            return item
    return pairs[-1]


def month_weight(d):  # growth with a Black Friday spike (like the real data)
    idx = (d.year - 2016) * 12 + d.month - 9
    w = 1 + max(idx, 0) * 0.9
    if (d.year, d.month) == (2017, 11):
        w *= 1.7
    if (d.year, d.month) >= (2018, 9):
        w *= 0.03
    return w


def make(n_customers=4000, n_orders=4300, n_sellers=300, n_products=700, seed=42):
    rng = random.Random(seed)
    uid = lambda: uuid.UUID(int=rng.getrandbits(128)).hex  # noqa: E731
    zip_for = {c[0]: rng.randint(1000, 99000) for c in CITIES}

    customers = []
    unique_ids = [uid() for _ in range(int(n_customers * 0.97))]
    for _ in range(n_customers):
        city, state, _w = pick(rng, CITIES)
        customers.append([uid(), rng.choice(unique_ids), zip_for[city] + rng.randint(0, 50), city, state])

    sellers = []
    for _ in range(n_sellers):
        city, state, _w = pick(rng, CITIES)
        city = rng.choice(SELLER_CITY_VARIANTS.get(city, [city]))
        sellers.append([uid(), zip_for.get(city, 13000) + rng.randint(0, 50), city, state])

    cats = [c for c in CATEGORIES]
    products = []
    for _ in range(n_products):
        if rng.random() < 0.02:
            cat = None
        else:
            cat = pick(rng, [(c[0], c[2]) for c in cats])[0]
        products.append([uid(), cat, rng.randint(20, 70) if cat else None, rng.randint(80, 2500) if cat else None,
                         rng.randint(1, 6) if cat else None, rng.choice([150, 300, 450, 700, 1000, 2000, 5000]),
                         rng.randint(16, 60), rng.randint(2, 40), rng.randint(11, 50)])
    mean_price = {c[0]: c[3] for c in cats}

    # order dates
    days = [datetime(2016, 9, 4) + timedelta(days=i) for i in range((datetime(2018, 10, 17) - datetime(2016, 9, 4)).days)]
    weights = [month_weight(d) for d in days]
    orders, items, payments, reviews = [], [], [], []
    for _ in range(n_orders):
        order_id = uid()
        cust = rng.choice(customers)[0]
        status = pick(rng, STATUS)[0]
        day = rng.choices(days, weights)[0]
        ts = day + timedelta(seconds=rng.randint(0, 86399))
        approved = ts + timedelta(minutes=rng.randint(5, 600))
        carrier = approved + timedelta(days=rng.randint(1, 4))
        deliver = carrier + timedelta(days=rng.randint(2, 20))
        estimated = ts + timedelta(days=rng.randint(12, 40))
        fmt = lambda x: x.strftime("%Y-%m-%d %H:%M:%S") if x else None  # noqa: E731
        if status in ("created", "approved", "canceled", "unavailable", "invoiced", "processing"):
            deliver = None
            carrier = None if status in ("created", "approved", "canceled", "unavailable") else carrier
        if status == "shipped":
            deliver = None
        orders.append([order_id, cust, status, fmt(ts), fmt(approved) if status != "created" else None, fmt(carrier), fmt(deliver), fmt(estimated)])
        total = 0.0
        n_items = 1 + (rng.random() < 0.12) + (rng.random() < 0.04)
        for k in range(1, n_items + 1):
            p = rng.choice(products)
            m = mean_price.get(p[1], 100)
            price = round(max(5.0, rng.lognormvariate(math.log(m * 0.8), 0.7)), 2)
            freight = round(max(4.0, rng.gauss(19, 8)), 2)
            total += price + freight
            items.append([order_id, k, p[0], rng.choice(sellers)[0], fmt(ts + timedelta(days=rng.randint(3, 9))), price, freight])
        ptype = pick(rng, PAY)[0]
        payments.append([order_id, 1, ptype, 1 if ptype != "credit_card" else rng.choice([1, 1, 1, 2, 3, 4, 6, 10]), round(total, 2)])
        if rng.random() < 0.99:
            score = rng.choices([1, 2, 3, 4, 5], [11, 3, 8, 19, 59])[0]
            if status == "delivered" and deliver and deliver > datetime.strptime(estimated.strftime("%Y-%m-%d"), "%Y-%m-%d") and rng.random() < 0.5:
                score = rng.choice([1, 1, 2])
            reviews.append([uid(), order_id, score, None, None, fmt(deliver or approved), fmt((deliver or approved) + timedelta(days=1))])

    geo = []
    for city, state, _w in CITIES:
        for _ in range(25):
            geo.append([zip_for[city] + rng.randint(0, 50), round(rng.uniform(-30, -3), 6), round(rng.uniform(-60, -35), 6), city, state])
    translation = [[c[0], c[1]] for c in cats if c[1]]
    return {"customers": customers, "geolocation": geo, "order_items": items, "order_payments": payments,
            "order_reviews": reviews, "orders": orders, "products": products, "sellers": sellers,
            "product_category_name_translation": translation}


def main():
    csv_dir = OUT / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    data = make()
    for table, rows in data.items():
        fname, cols = OLIST[table]
        with open(csv_dir / fname, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([c for c, _ in cols])
            w.writerows(rows)
    counts = load_csv_dir(csv_dir, OUT / "olist_demo.sqlite")
    print("wrote", OUT / "olist_demo.sqlite", counts)


if __name__ == "__main__":
    main()
