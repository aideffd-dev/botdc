import os
import random
from pathlib import Path

import discord
from discord.ext import commands

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


BASE_DIR = Path(__file__).resolve().parent


def load_env(env_path: Path | str = BASE_DIR / ".env") -> None:
    env_file = Path(env_path)
    if not env_file.exists():
        return

    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


load_env()
TOKEN = os.getenv("TOKEN")
if not TOKEN:
    raise RuntimeError("Token do Discord não encontrado. Crie um arquivo .env com TOKEN=seu_token_aqui.")

intents = discord.Intents.default()
intents.message_content = True

bot = commands.Bot(command_prefix='!', intents=intents)

GAME_TARGETS = [
    "person",
    "dog",
    "cat",
    "car",
    "bicycle",
    "truck",
    "motorcycle",
    "chair",
    "bottle",
    "cell phone",
    "bird",
    "cow",
    "potted plant",
]

TARGET_TRANSLATIONS = {
    "person": "pessoa",
    "dog": "cachorro",
    "cat": "gato",
    "car": "carro",
    "bicycle": "bicicleta",
    "truck": "caminhão",
    "motorcycle": "motocicleta",
    "chair": "cadeira",
    "bottle": "garrafa",
    "cell phone": "celular",
    "bird": "pássaro",
    "cow": "vaca",
    "potted plant": "vaso de planta",
}

ACTIVE_GAMES = {}


def normalize_label(label: str) -> str:
    return "".join(ch.lower() for ch in label if ch.isalnum())


def translate_target(target: str) -> str:
    return TARGET_TRANSLATIONS.get(target, target)


async def download_attachment(attachment):
    save_dir = Path("downloads")

    if save_dir.exists():
        if not save_dir.is_dir():
            raise NotADirectoryError(f"O caminho '{save_dir}' existe, mas não é uma pasta.")
    else:
        save_dir.mkdir(parents=True, exist_ok=True)

    safe_name = attachment.filename.replace("/", "_").replace("\\", "_")
    file_path = save_dir / safe_name

    await attachment.save(file_path)
    return file_path


def analyze_image_with_yolo(image_path: str, target: str):
    if YOLO is None:
        return {
            "success": False,
            "message": "O pacote `ultralytics` não está instalado. Instale com: `pip install ultralytics`",
            "detected": [],
        }

    model = YOLO("yolov8n.pt")
    results = model(str(image_path), verbose=False)

    detected = []
    for result in results:
        names = result.names
        for box in result.boxes:
            class_id = int(box.cls[0]) if hasattr(box.cls, "__len__") else int(box.cls)
            label = names[class_id]
            confidence = float(box.conf[0]) if hasattr(box.conf, "__len__") else float(box.conf)
            detected.append({"label": label, "confidence": confidence})

    normalized_target = normalize_label(target)
    matches = [item for item in detected if normalize_label(item["label"]) == normalized_target]
    display_target = translate_target(target)

    if matches:
        best_match = max(matches, key=lambda item: item["confidence"])
        return {
            "success": True,
            "message": f"✅ Acertou! A IA reconheceu {display_target} com confiança de {best_match['confidence']:.2f}.",
            "detected": detected,
        }

    return {
        "success": False,
        "message": f"❌ Não foi identificado {display_target}. A IA detectou: {', '.join(item['label'] for item in detected) if detected else 'nenhum objeto relevante'}.",
        "detected": detected,
    }


@bot.event
async def on_ready():
    print(f'Logado como {bot.user.name} - {bot.user.id}')
    print('------')


@bot.command()
async def ping(ctx):
    await ctx.send('Pong!')


@bot.command()
async def hello(ctx):
    await ctx.send('Hello, world!')


@bot.command()
async def start(ctx):
    target = random.choice(GAME_TARGETS)
    ACTIVE_GAMES[ctx.author.id] = target
    translated_target = translate_target(target)
    await ctx.send(
        f"🚀 Jogo iniciado! Encontre uma imagem de: **{translated_target}**\n"
        "Depois envie a imagem junto com o comando `!check` para validar."
    )


@bot.command()
async def check(ctx):
    if ctx.author.id not in ACTIVE_GAMES:
        await ctx.send('Você precisa iniciar o desafio com `!start` antes de verificar uma imagem.')
        return

    if not ctx.message.attachments:
        await ctx.send('Nenhuma imagem foi enviada. Anexe uma imagem ao comando `!check`.')
        return

    target = ACTIVE_GAMES.pop(ctx.author.id)
    attachment = ctx.message.attachments[0]

    try:
        image_path = await download_attachment(attachment)
        result = analyze_image_with_yolo(image_path, target)
        await ctx.send(result["message"])
    except Exception as e:
        await ctx.send(f"Ocorreu um erro ao analisar a imagem: {e}")


bot.run(TOKEN)