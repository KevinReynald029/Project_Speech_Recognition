import { PracticeSentence, WordAnalysis, PhonemeItem, PronunciationStatus } from '../types';
import { phonemeInfo } from '../data/phonemes';
import type { BackendResult } from './practiceSocket';

// Empty string = same origin (the Vite dev server proxies /api and /ws to the backend).
export const API_BASE: string = (import.meta.env.VITE_API_BASE as string | undefined) ?? '';

/**
 * Phone score thresholds (0-100). Below PHONE_NEEDS_PRACTICE matches the backend's
 * calibrated mispronunciation threshold (0.8047 on the 0-1 scale); the backend also
 * sends `needs_practice` per phone and that flag takes priority.
 */
const PHONE_NEEDS_PRACTICE = 80.5;
const PHONE_EXCELLENT = 90;

export interface Assessment {
  overallScore: number;
  correctWordCount: number;
  incorrectWordCount: number;
  words: WordAnalysis[];
  warnings: string[];
}

// ---------- Exercises (from handoff/levels.json via the backend) ----------

interface ExerciseDto {
  id: string;
  text: string;
}

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, { headers: { Accept: 'application/json' } });
  if (!response.ok) throw new Error(`Server returned ${response.status} for ${path}`);
  return (await response.json()) as T;
}

/** Backend text is uppercase without punctuation; make it readable. */
export function displayText(text: string): string {
  const lower = text.toLowerCase().replace(/\bi\b/g, 'I');
  return lower.charAt(0).toUpperCase() + lower.slice(1);
}

export async function fetchPracticeSentences(): Promise<PracticeSentence[]> {
  const levels = await getJson<{ level: string; exercise_count: number }[]>('/api/v1/levels');
  const perLevel = await Promise.all(
    levels.map(async ({ level }) => ({
      level,
      items: await getJson<ExerciseDto[]>(`/api/v1/levels/${encodeURIComponent(level)}/exercises`),
    }))
  );
  const sentences: PracticeSentence[] = [];
  for (const { level, items } of perLevel) {
    for (const item of items) {
      sentences.push({
        id: item.id,
        title: item.text,
        text: displayText(item.text),
        category: level,
        difficulty: level as PracticeSentence['difficulty'],
        words: [],
        overallScore: 0,
        correctCount: 0,
        incorrectCount: 0,
      });
    }
  }
  return sentences;
}

// ---------- Backend result -> UI model ----------

function phoneStatus(score: number, needsPractice: boolean): PronunciationStatus {
  if (needsPractice || score < PHONE_NEEDS_PRACTICE) return 'incorrect';
  if (score < PHONE_EXCELLENT) return 'warning';
  return 'correct';
}

const RANK: Record<PronunciationStatus, number> = { incorrect: 0, warning: 1, correct: 2 };

export function adaptResult(result: BackendResult, sentence: PracticeSentence): Assessment {
  if (result.status !== 'ok' || result.phoneme_accuracy_summary === null) {
    throw new Error(result.error?.message ?? 'Scoring failed.');
  }
  const shown = sentence.text.split(/\s+/).filter(Boolean);

  const words: WordAnalysis[] = result.words.map((w, i) => {
    const phonemes: PhonemeItem[] = w.phones.map((p) => {
      const info = phonemeInfo(p.target);
      const score = Math.round(p.score);
      return {
        symbol: `/${info.ipa}/`,
        score,
        status: phoneStatus(p.score, p.needs_practice),
        label: info.label,
        tip: info.tip,
        mouthGuide: { tongue: info.tongue, lips: info.lips, vocalCords: info.voicing },
      };
    });
    // A word is only as good as its weakest sound.
    const status = phonemes.reduce<PronunciationStatus>(
      (worst, p) => (RANK[p.status] < RANK[worst] ? p.status : worst),
      'correct'
    );
    const word = shown[i] ?? w.word;
    const weak = phonemes.filter((p) => p.status === 'incorrect').map((p) => p.symbol);
    return {
      id: `w-${i}`,
      word,
      cleanWord: word.replace(/[^a-zA-Z']/g, ''),
      ipa: `/${phonemes.map((p) => p.symbol.slice(1, -1)).join('')}/`,
      score: Math.round(w.phoneme_accuracy_summary),
      status,
      phonemes,
      feedback:
        status === 'correct'
          ? 'Clear pronunciation.'
          : weak.length > 0
          ? `Practice ${weak.join(', ')}.`
          : 'Almost there; listen to the model and try again.',
    };
  });

  return {
    overallScore: Math.round(result.phoneme_accuracy_summary),
    correctWordCount: words.filter((w) => w.status === 'correct').length,
    incorrectWordCount: words.filter((w) => w.status === 'incorrect').length,
    words,
    warnings: result.warnings ?? [],
  };
}
