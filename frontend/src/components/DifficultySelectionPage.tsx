import React from 'react';

export type DifficultyLevel = 'Easy' | 'Medium' | 'Hard';

interface DifficultySelectionPageProps {
  loading?: boolean;
  error?: string | null;
  onReload?: () => void;
  onSelectDifficulty: (difficulty: DifficultyLevel) => void;
}

const DIFFICULTIES: Array<{
  key: DifficultyLevel;
  label: string;
  outlineClass: string;
}> = [
  {
    key: 'Easy',
    label: 'Easy',
    outlineClass:
      'border-[#58cc02] text-[#58cc02] hover:bg-[#58cc02]/10 focus-visible:ring-[#58cc02]',
  },
  {
    key: 'Medium',
    label: 'Medium',
    outlineClass:
      'border-[#ff9600] text-[#ff9600] hover:bg-[#ff9600]/10 focus-visible:ring-[#ff9600]',
  },
  {
    key: 'Hard',
    label: 'Hard',
    outlineClass:
      'border-[#ff4b4b] text-[#ff4b4b] hover:bg-[#ff4b4b]/10 focus-visible:ring-[#ff4b4b]',
  },
];

export const DifficultySelectionPage: React.FC<DifficultySelectionPageProps> = ({
  loading = false,
  error = null,
  onReload,
  onSelectDifficulty,
}) => {
  return (
    <div className="max-w-5xl w-full mx-auto min-h-[calc(100vh-88px)] pt-4 pb-12 sm:pt-8 sm:pb-16 flex flex-col">
      <div className="text-center px-1">
        <h1 className="text-3xl sm:text-4xl md:text-5xl font-black text-white tracking-tight">
          Select Sentence Difficulty
        </h1>
      </div>

      {error && (
        <div
          role="alert"
          className="max-w-2xl mx-auto mt-6 w-full rounded-2xl border-2 border-[#ff4b4b]/50 bg-[#ff4b4b]/10 px-5 py-4 text-sm font-semibold text-[#ff8a8a] flex flex-col sm:flex-row sm:items-center gap-3 justify-between"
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

      {/* 3 Large Outlined Difficulty Box Buttons in a Row */}
      <div className="flex-1 flex items-center py-10 sm:py-14">
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-6 sm:gap-8 w-full">
          {DIFFICULTIES.map((diff) => (
            <button
              key={diff.key}
              type="button"
              disabled={loading}
              onClick={() => onSelectDifficulty(diff.key)}
              className={`w-full min-h-[160px] sm:min-h-[240px] rounded-3xl border-3 bg-transparent flex items-center justify-center p-8 transition-all duration-150 cursor-pointer active:scale-[0.98] disabled:opacity-60 disabled:cursor-wait ${diff.outlineClass}`}
            >
              <span className="text-3xl sm:text-4xl md:text-5xl font-black tracking-tight">
                {diff.label}
              </span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
