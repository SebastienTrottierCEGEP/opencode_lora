#!/usr/bin/env python3

import json
import os
import sys
import urllib.error
import urllib.request


def get_slots() -> list[dict]:
    url = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080").rstrip("/") + "/slots"
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=5) as response:
        result = json.load(response)
    if not isinstance(result, list) or not all(isinstance(slot, dict) for slot in result):
        raise ValueError("Unexpected response from llama-server /slots.")
    return result


def get_metrics() -> dict[str, int]:
    url = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080").rstrip("/") + "/metrics"
    request = urllib.request.Request(url, headers={"Accept": "text/plain"})
    with urllib.request.urlopen(request, timeout=5) as response:
        body = response.read().decode("utf-8")

    wanted = {
        "llamacpp:prompt_tokens_total",
        "llamacpp:prompt_tokens_cached_total",
    }
    metrics = {}
    for line in body.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] in wanted:
            metrics[fields[0]] = int(float(fields[1]))
    if not wanted.issubset(metrics):
        raise ValueError("les compteurs cumulatifs sont absents; redémarrez llama-server avec --metrics")
    return metrics


def format_count(value: object) -> str:
    return f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else "indisponible"


def main() -> int:
    try:
        slots = get_slots()
    except (OSError, TimeoutError, urllib.error.URLError, json.JSONDecodeError, ValueError) as error:
        print(f"Impossible de lire les statistiques KV de llama-server: {error}", file=sys.stderr)
        return 1
    try:
        metrics = get_metrics()
    except (OSError, TimeoutError, urllib.error.URLError, UnicodeDecodeError, ValueError) as error:
        metrics = {}
        metrics_error = str(error)
    else:
        metrics_error = ""

    if not slots:
        print("llama-server n'a retourné aucun slot.")
        return 0

    print("Statistiques KV llama.cpp")
    for slot in slots:
        slot_id = format_count(slot.get("id"))
        processing = slot.get("is_processing")
        state = "actif" if processing is True else "inactif" if processing is False else "inconnu"
        prompt_tokens = slot.get("n_prompt_tokens")

        print(f"\nSlot {slot_id} — {state}")
        print(f"  Fenêtre de contexte: {format_count(slot.get('n_ctx'))} tokens")
        print(f"  Prompt conservé dans le slot: {format_count(prompt_tokens)} tokens")

    print("\nStatistiques cumulées depuis le démarrage du serveur:")
    if metrics_error:
        print(f"  Métriques indisponibles: {metrics_error}")
    else:
        processed = metrics.get("llamacpp:prompt_tokens_total")
        cached = metrics.get("llamacpp:prompt_tokens_cached_total")
        print(f"  Tokens de prompt traités: {format_count(processed)}")
        print(f"  Tokens de prompt réutilisés depuis le KV: {format_count(cached)}")
        if isinstance(processed, int) and isinstance(cached, int) and processed + cached > 0:
            ratio = cached / (processed + cached) * 100
            print(f"  Taux de réutilisation: {ratio:.1f}%")
    print("Ces compteurs ne mesurent pas la VRAM occupée par le KV.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
