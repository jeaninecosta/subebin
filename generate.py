#!/usr/bin/env python3
"""
Binaural Studio — Gerador principal
Uso:
  python generate.py                  # gera tudo
  python generate.py --id sono-restaurador  # só uma categoria
  python generate.py --modo binaural  # só modo binaural
  python generate.py --dur 10         # só duração 10min
"""
import os
import sys
import argparse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from config import CATEGORIAS, DURAÇÕES, MODOS
from audio import gerar_audio
from tts_gen import obter_subliminal

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def nome_arquivo(categoria_id, duracao, modo):
    return OUTPUT_DIR / f"{categoria_id}_{duracao}min_{modo}.mp3"


def main():
    parser = argparse.ArgumentParser(description="Binaural Studio — Gerador de áudios")
    parser.add_argument("--id", help="ID da categoria (ex: sono-restaurador)")
    parser.add_argument("--modo", choices=MODOS, help="binaural ou subliminal")
    parser.add_argument("--dur", type=int, choices=DURAÇÕES, help="Duração em minutos (1, 5, 10, 20, 30)")
    args = parser.parse_args()

    cats = [c for c in CATEGORIAS if not args.id or c["id"] == args.id]
    modos = [args.modo] if args.modo else MODOS
    durs = [args.dur] if args.dur else DURAÇÕES

    total = len(cats) * len(modos) * len(durs)
    print(f"\n🎵 Binaural Studio — {total} arquivo(s) a gerar\n")

    gerados = 0
    pulados = 0

    for cat in cats:
        print(f"\n▶ {cat['nome']} ({cat['onda']} · {cat['beat_freq']} Hz)")

        # Obtém TTS uma vez por categoria (com cache)
        sub_mono = None
        if "subliminal" in modos:
            sub_mono = obter_subliminal(cat["id"])

        for modo in modos:
            for dur in durs:
                output = nome_arquivo(cat["id"], dur, modo)

                if output.exists():
                    print(f"  ↩ Já existe: {output.name}")
                    pulados += 1
                    continue

                print(f"  → {output.name} ({dur} min, {modo})...")
                try:
                    gerar_audio(
                        categoria=cat,
                        duracao_min=dur,
                        modo=modo,
                        output_path=str(output),
                        sub_mono=sub_mono if modo == "subliminal" else None,
                    )
                    gerados += 1
                except Exception as e:
                    print(f"  ✗ Erro: {e}")

    print(f"\n✅ Concluído — {gerados} gerados, {pulados} pulados (já existiam)")
    print(f"📁 Arquivos em: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
