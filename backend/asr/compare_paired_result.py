import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

VOSK_FILE = ROOT / "backend" / "reports" / "asr" / "noise_detail.csv"
WHISPER_FILE = ROOT / "reports" / "asr" / "whisper_noise_detail.csv"

def load_results(file_path):
    with open(file_path, "r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))

vosk = load_results(VOSK_FILE)
whisper = load_results(WHISPER_FILE)

whisper_lookup = {
    (row["audio"], row["condition"]): row
    for row in whisper
}

paired = []

for v_row in vosk:
    key = (v_row["audio"], v_row["condition"])

    if key in whisper_lookup:
        w_row = whisper_lookup[key]

        paired.append({
            "audio": key[0],
            "condition": key[1],
            "wer_vosk": float(v_row["wer"]),
            "wer_whisper": float(w_row["wer"])
        })

if not paired:
    raise ValueError("No matching audio-condition pairs found.")

print(f"Total paired results: {len(paired)}")
print("Paired Comparison (WER)")

for condition in ["clean", "20dB", "10dB", "5dB"]:
    subset = [row for row in paired if row["condition"] == condition]

    if not subset:
        continue

    vosk_wins = sum(r["wer_vosk"] < r["wer_whisper"] for r in subset)
    whisper_wins = sum(r["wer_whisper"] < r["wer_vosk"] for r in subset)
    ties = sum(r["wer_vosk"] == r["wer_whisper"] for r in subset)

    avg_vosk = sum(r["wer_vosk"] for r in subset) / len(subset)
    avg_whisper = sum(r["wer_whisper"] for r in subset) / len(subset)

    print(f"\nCondition: {condition}")
    print(f"Samples: {len(subset)}")
    print(f"Average Vosk WER: {avg_vosk:.4f}")
    print(f"Average Whisper WER: {avg_whisper:.4f}")
    print(f"Vosk wins: {vosk_wins}")
    print(f"Whisper wins: {whisper_wins}")
    print(f"Ties: {ties}")

output = ROOT / "reports" / "asr" / "paired_comparison.csv"
output.parent.mkdir(parents=True, exist_ok=True)

with open(output, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["audio", "condition", "wer_vosk", "wer_whisper"]
    )
    writer.writeheader()
    writer.writerows(paired)

print(f"\nPaired results saved to: {output}")