// Pronunciation hints for the 39 ARPAbet phonemes used by the backend
// (backend/handoff/phoneme_vocab.json). Keys have no stress digit.
// Each entry: IPA symbol, short label, practical tip, tongue/lip position, voicing.

export interface PhonemeInfo {
  ipa: string;
  label: string;
  tip: string;
  tongue: string;
  lips: string;
  voicing: 'Vibrating (Voiced)' | 'No Vibration (Voiceless)';
}

const V = 'Vibrating (Voiced)' as const;
const U = 'No Vibration (Voiceless)' as const;

export const PHONEME_INFO: Record<string, PhonemeInfo> = {
  // ---- Vowels ----
  AA: { ipa: 'ɑ', label: 'Open back vowel (father)', tip: 'Open your jaw wide and keep the sound relaxed and low.', tongue: 'Low and pulled back', lips: 'Unrounded, jaw open', voicing: V },
  AE: { ipa: 'æ', label: 'Open front vowel (cat)', tip: 'Drop the jaw and spread the lips slightly; it is wider than the "e" in "bed".', tongue: 'Low, front of mouth', lips: 'Slightly spread, jaw open', voicing: V },
  AH: { ipa: 'ʌ', label: 'Mid central vowel (cup, about)', tip: 'Keep it short and relaxed, with no lip rounding.', tongue: 'Middle of the mouth, relaxed', lips: 'Neutral', voicing: V },
  AO: { ipa: 'ɔ', label: 'Open-mid back vowel (thought)', tip: 'Round the lips a little and keep the tongue low at the back.', tongue: 'Low-mid, pulled back', lips: 'Slightly rounded', voicing: V },
  AW: { ipa: 'aʊ', label: 'Diphthong (now)', tip: 'Start open like "ah" and glide toward "oo", rounding the lips at the end.', tongue: 'Low, then rising at the back', lips: 'Open, then rounding', voicing: V },
  AY: { ipa: 'aɪ', label: 'Diphthong (price)', tip: 'Start open like "ah" and glide up toward "ee".', tongue: 'Low, then rising to the front', lips: 'Open, then spreading', voicing: V },
  EH: { ipa: 'ɛ', label: 'Mid front vowel (dress)', tip: 'Keep it short; the jaw is only half open and the lips stay relaxed.', tongue: 'Mid, front of mouth', lips: 'Slightly spread', voicing: V },
  ER: { ipa: 'ɝ', label: 'R-colored vowel (nurse)', tip: 'Pull the tongue back and up as for "r" and hold the vowel; do not add an extra "uh".', tongue: 'Bunched or curled back, not touching the roof', lips: 'Slightly rounded', voicing: V },
  EY: { ipa: 'eɪ', label: 'Diphthong (face)', tip: 'Glide from "eh" to "ih"; do not stop on a single flat vowel.', tongue: 'Mid front, rising', lips: 'Slightly spread', voicing: V },
  IH: { ipa: 'ɪ', label: 'Short front vowel (kit)', tip: 'Make it short and relaxed; it is not the long "ee" of "sheep".', tongue: 'High-mid front, relaxed', lips: 'Relaxed', voicing: V },
  IY: { ipa: 'i', label: 'Long front vowel (fleece)', tip: 'Smile slightly and hold the vowel a little longer.', tongue: 'High and forward', lips: 'Spread, like a smile', voicing: V },
  OW: { ipa: 'oʊ', label: 'Diphthong (goat)', tip: 'Glide from "oh" to "oo" with rounded lips.', tongue: 'Mid back, rising', lips: 'Rounded, tightening', voicing: V },
  OY: { ipa: 'ɔɪ', label: 'Diphthong (choice)', tip: 'Start with a rounded "aw" and glide to "ee".', tongue: 'Back-low, moving to high front', lips: 'Rounded, then spread', voicing: V },
  UH: { ipa: 'ʊ', label: 'Short back vowel (foot)', tip: 'Short and relaxed with lightly rounded lips; not the long "oo" of "food".', tongue: 'High-mid back, relaxed', lips: 'Lightly rounded', voicing: V },
  UW: { ipa: 'u', label: 'Long back vowel (goose)', tip: 'Round the lips firmly and hold the vowel slightly longer.', tongue: 'High and back', lips: 'Tightly rounded', voicing: V },

  // ---- Stops ----
  B: { ipa: 'b', label: 'Voiced bilabial stop', tip: 'Close both lips, then release with the voice already on.', tongue: 'Resting, not involved', lips: 'Pressed together, then released', voicing: V },
  P: { ipa: 'p', label: 'Voiceless bilabial stop', tip: 'Release a small puff of air at the start of a word; the voice stays off.', tongue: 'Resting, not involved', lips: 'Pressed together, then released', voicing: U },
  D: { ipa: 'd', label: 'Voiced alveolar stop', tip: 'Touch the tongue tip to the ridge behind the upper teeth and release with voice.', tongue: 'Tip on the alveolar ridge', lips: 'Neutral', voicing: V },
  T: { ipa: 't', label: 'Voiceless alveolar stop', tip: 'Touch the tongue tip to the ridge behind the upper teeth; do not voice it.', tongue: 'Tip on the alveolar ridge', lips: 'Neutral', voicing: U },
  G: { ipa: 'ɡ', label: 'Voiced velar stop', tip: 'Raise the back of the tongue to the soft palate and release with voice.', tongue: 'Back of tongue touching the soft palate', lips: 'Neutral', voicing: V },
  K: { ipa: 'k', label: 'Voiceless velar stop', tip: 'Raise the back of the tongue to the soft palate and release with a small puff of air.', tongue: 'Back of tongue touching the soft palate', lips: 'Neutral', voicing: U },

  // ---- Affricates ----
  CH: { ipa: 'tʃ', label: 'Voiceless affricate (church)', tip: 'A "t" closure released into "sh"; no voice.', tongue: 'Blade against the palate, then released', lips: 'Slightly rounded', voicing: U },
  JH: { ipa: 'dʒ', label: 'Voiced affricate (judge)', tip: 'A "d" closure released into "zh" with the voice on.', tongue: 'Blade against the palate, then released', lips: 'Slightly rounded', voicing: V },

  // ---- Fricatives ----
  F: { ipa: 'f', label: 'Voiceless labiodental fricative', tip: 'Rest the upper teeth on the lower lip and blow air without voice.', tongue: 'Resting', lips: 'Upper teeth on lower lip', voicing: U },
  V: { ipa: 'v', label: 'Voiced labiodental fricative', tip: 'Same position as "f" but add voice and feel the lip buzz.', tongue: 'Resting', lips: 'Upper teeth on lower lip', voicing: V },
  TH: { ipa: 'θ', label: 'Voiceless dental fricative (think)', tip: 'Put the tongue tip lightly between the teeth and blow air; do not replace it with "t" or "s".', tongue: 'Tip between the teeth', lips: 'Neutral, teeth slightly apart', voicing: U },
  DH: { ipa: 'ð', label: 'Voiced dental fricative (this)', tip: 'Same tongue position as "th" in "think" but add voice; do not replace it with "d".', tongue: 'Tip between the teeth', lips: 'Neutral, teeth slightly apart', voicing: V },
  S: { ipa: 's', label: 'Voiceless alveolar fricative', tip: 'Keep the tongue close to the ridge and push a steady, thin stream of air.', tongue: 'Tip near the alveolar ridge', lips: 'Slightly spread', voicing: U },
  Z: { ipa: 'z', label: 'Voiced alveolar fricative', tip: 'Same as "s" but with voice; feel the buzz, especially at the end of words.', tongue: 'Tip near the alveolar ridge', lips: 'Slightly spread', voicing: V },
  SH: { ipa: 'ʃ', label: 'Voiceless postalveolar fricative', tip: 'Pull the tongue back a little from "s" and round the lips slightly.', tongue: 'Blade raised toward the palate', lips: 'Slightly rounded', voicing: U },
  ZH: { ipa: 'ʒ', label: 'Voiced postalveolar fricative (measure)', tip: 'Same as "sh" but with voice.', tongue: 'Blade raised toward the palate', lips: 'Slightly rounded', voicing: V },
  HH: { ipa: 'h', label: 'Voiceless glottal fricative', tip: 'Breathe out gently through an open mouth; do not tighten the throat.', tongue: 'Takes the shape of the next vowel', lips: 'Neutral', voicing: U },

  // ---- Nasals ----
  M: { ipa: 'm', label: 'Bilabial nasal', tip: 'Close the lips and let the voice flow through the nose.', tongue: 'Resting', lips: 'Pressed together', voicing: V },
  N: { ipa: 'n', label: 'Alveolar nasal', tip: 'Touch the tongue tip to the ridge behind the upper teeth and let the voice flow through the nose.', tongue: 'Tip on the alveolar ridge', lips: 'Neutral', voicing: V },
  NG: { ipa: 'ŋ', label: 'Velar nasal (sing)', tip: 'Raise the back of the tongue and finish with the nasal sound; do not add a hard "g".', tongue: 'Back of tongue touching the soft palate', lips: 'Neutral', voicing: V },

  // ---- Approximants ----
  L: { ipa: 'l', label: 'Alveolar lateral', tip: 'Touch the tongue tip to the ridge and let the voice flow around the sides.', tongue: 'Tip on the alveolar ridge', lips: 'Neutral', voicing: V },
  R: { ipa: 'ɹ', label: 'English "r"', tip: 'Curl or bunch the tongue back without touching the roof of the mouth; do not roll it.', tongue: 'Curled or bunched, not touching', lips: 'Slightly rounded', voicing: V },
  W: { ipa: 'w', label: 'Labio-velar glide', tip: 'Round the lips tightly, then open quickly into the next vowel.', tongue: 'Back raised', lips: 'Tightly rounded', voicing: V },
  Y: { ipa: 'j', label: 'Palatal glide (yes)', tip: 'Start from "ee" and glide quickly into the next vowel.', tongue: 'Front raised toward the palate', lips: 'Spread', voicing: V },
};

export function phonemeInfo(arpabet: string): PhonemeInfo {
  const key = arpabet.replace(/[0-9]/g, '').toUpperCase();
  return (
    PHONEME_INFO[key] ?? {
      ipa: key.toLowerCase(),
      label: 'Phoneme',
      tip: 'Listen to the model audio and repeat this sound slowly.',
      tongue: 'See the model audio',
      lips: 'See the model audio',
      voicing: V,
    }
  );
}
