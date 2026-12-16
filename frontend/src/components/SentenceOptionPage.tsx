import React, { useMemo, useState, useEffect } from 'react';
import { Volume2, Search, X, ArrowLeft, Check } from 'lucide-react';
import { PracticeSentence } from '../types';
import { speakText } from '../utils/audio';
import type { DifficultyLevel } from './DifficultySelectionPage';

interface SentenceOptionPageProps {
  difficulty: DifficultyLevel;
  sentences: PracticeSentence[];
  completedIds?: Set<string>;
  loading?: boolean;
  error?: string | null;
  onReload?: () => void;
  onBackToDifficulty: () => void;
  onSelectSentence: (sentence: PracticeSentence) => void;
}

const DIFFICULTY_COLORS: Record<DifficultyLevel, string> = {
  Easy: 'text-[#58cc02]',
  Medium: 'text-[#ff9600]',
  Hard: 'text-[#ff4b4b]',
};

export const SentenceOptionPage: React.FC<SentenceOptionPageProps> = ({
  difficulty,
  sentences,
  completedIds = new Set<string>(),
  loading = false,
  error = null,
  onReload,
  onBackToDifficulty,
  onSelectSentence,
}) => {
  const [playingSentenceId, setPlayingSentenceId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [visibleCount, setVisibleCount] = useState(10);
  const PAGE_SIZE = 10;

  useEffect(() => {
    setVisibleCount(PAGE_SIZE);
    setSearchQuery('');
  }, [difficulty]);

  const handlePlayAudio = async (e: React.MouseEvent, sentence: PracticeSentence) => {
    e.stopPropagation();
    setPlayingSentenceId(sentence.id);
    await speakText(sentence.text, 0.85);
    setPlayingSentenceId(null);
  };

  const filteredSentences = useMemo(() => {
    const inDifficulty = sentences.filter((s) => s.difficulty === difficulty);
    const q = searchQuery.trim().toLowerCase();
    if (!q) return inDifficulty;

    const matches = inDifficulty.filter((s) => s.text.toLowerCase().includes(q));
    matches.sort((a, b) => {
      const aText = a.text.toLowerCase();
      const bText = b.text.toLowerCase();
      const aExact = aText === q ? 0 : aText.startsWith(q) ? 1 : 2;
      const bExact = bText === q ? 0 : bText.startsWith(q) ? 1 : 2;
      if (aExact !== bExact) return aExact - bExact;
      return aText.length - bText.length;
    });
    return matches;
  }, [sentences, difficulty, searchQuery]);

  const completedInDifficultyCount = useMemo(
    () =>
      sentences.filter(
        (s) => s.difficulty === difficulty && completedIds.has(s.id)
      ).length,
    [sentences, difficulty, completedIds]
  );

  const shownSentences = filteredSentences.slice(0, visibleCount);

  return (
    <div className="w-full pt-1 pb-10 flex flex-col gap-6 sm:gap-8">
      {/* Top-left Back to Difficulty directly under PitchPerfect logo */}
      <div className="w-full flex justify-start">
        <button
          type="button"
          onClick={onBackToDifficulty}
          className="inline-flex items-center gap-2 text-sm font-bold text-[#afbbcf] hover:text-white transition-colors cursor-pointer"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Back to Difficulty</span>
        </button>
      </div>

      <div className="max-w-4xl w-full mx-auto flex flex-col gap-6 sm:gap-8">
        {/* Title Row: Select Target Sentence (left) & Difficulty Label (flush right with search bar) */}
        <div className="w-full flex items-baseline justify-between gap-4">
          <h1 className="text-2xl sm:text-3xl md:text-4xl font-black text-white">
            Select Target Sentence
          </h1>
          <span className={`text-xl sm:text-2xl md:text-3xl font-black shrink-0 ${DIFFICULTY_COLORS[difficulty]}`}>
            {difficulty}
          </span>
        </div>

        {/* Live Search Input */}
        <div className="relative w-full">
          <Search className="w-5 h-5 text-[#afbbcf] absolute left-4 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => {
              setSearchQuery(e.target.value);
              setVisibleCount(PAGE_SIZE);
            }}
            placeholder="Search word or sentences...."
            aria-label="Search sentences"
            className="w-full pl-12 pr-11 py-3.5 rounded-2xl bg-[#18272e] border-2 border-[#37464f] focus:border-[#ffc800] focus:outline-none text-white placeholder-[#6f828e] font-semibold text-base transition-colors"
          />
          {searchQuery && (
            <button
              type="button"
              onClick={() => {
                setSearchQuery('');
                setVisibleCount(PAGE_SIZE);
              }}
              aria-label="Clear search"
              className="absolute right-3 top-1/2 -translate-y-1/2 p-1.5 rounded-lg text-[#afbbcf] hover:text-white hover:bg-[#202f36] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>

        {loading && sentences.length === 0 && (
          <p className="text-[#afbbcf] font-semibold">Loading sentences...</p>
        )}
        {error && (
          <div
            role="alert"
            className="rounded-2xl border-2 border-[#ff4b4b]/50 bg-[#ff4b4b]/10 px-5 py-4 text-sm font-semibold text-[#ff8a8a] flex flex-col sm:flex-row sm:items-center gap-3 justify-between"
          >
            <span>{error}</span>
            {onReload && (
              <button
                type="button"
                onClick={onReload}
                className="px-4 py-2 rounded-xl bg-[#ffc800] text-[#131f24] font-black uppercase text-xs cursor-pointer"
              >
                Retry
              </button>
            )}
          </div>
        )}

        {/* Filtered Sentences List */}
        <div className="flex flex-col gap-1">
          {!loading && filteredSentences.length === 0 && !error && (
            <p className="py-8 text-center text-[#afbbcf] font-semibold">
              No matching sentences found.
            </p>
          )}

          <div className="flex flex-col divide-y divide-[#202f36]">
            {shownSentences.map((s) => {
              const isPlaying = playingSentenceId === s.id;
              const isCompleted = completedIds.has(s.id);

              return (
                <div
                  key={s.id}
                  onClick={() => onSelectSentence(s)}
                  className="py-3.5 sm:py-4 flex items-center justify-between gap-4 group cursor-pointer hover:bg-white/[0.02] px-1 sm:px-2 rounded-xl transition-colors"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <span className="text-base sm:text-lg md:text-xl font-bold text-white group-hover:text-[#ffc800] transition-colors leading-snug">
                      {s.text}
                    </span>
                    {isCompleted && (
                      <span
                        className="inline-flex items-center justify-center w-5 h-5 sm:w-6 sm:h-6 rounded-full bg-[#58cc02]/20 text-[#58cc02] border border-[#58cc02]/40 shrink-0"
                        title="Completed (Score > 80)"
                        aria-label="Completed"
                      >
                        <Check className="w-3.5 h-3.5 stroke-[3]" />
                      </span>
                    )}
                  </div>

                  <div className="shrink-0">
                    <button
                      type="button"
                      onClick={(e) => handlePlayAudio(e, s)}
                      className="p-2 sm:p-2.5 bg-[#18272e] hover:bg-[#202f36] border border-[#37464f] text-[#ffc800] rounded-xl transition-all shadow-sm active:scale-95 cursor-pointer"
                      title="Listen sentence"
                      aria-label="Listen preview"
                    >
                      <Volume2 className={`w-4 h-4 sm:w-5 sm:h-5 ${isPlaying ? 'animate-bounce' : ''}`} />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>

          <div className="mt-4 w-full flex items-center justify-between gap-4 px-1 sm:px-2">
            <div>
              {filteredSentences.length > visibleCount && (
                <button
                  type="button"
                  onClick={() => setVisibleCount((c) => c + PAGE_SIZE)}
                  className="px-5 py-2.5 rounded-xl bg-[#202f36] hover:bg-[#283942] border border-[#37464f] text-sm font-bold text-[#ffc800] cursor-pointer"
                >
                  Show more
                </button>
              )}
            </div>

            <span className="text-sm sm:text-base font-bold text-[#afbbcf] tabular-nums">
              Completed: {completedInDifficultyCount}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};
