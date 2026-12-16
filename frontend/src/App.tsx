import React, { useState, useRef, useEffect, useCallback } from 'react';
import { Header } from './components/Header';
import { MicrophonePermissionPage } from './components/MicrophonePermissionPage';
import { DifficultySelectionPage, DifficultyLevel } from './components/DifficultySelectionPage';
import { SentenceOptionPage } from './components/SentenceOptionPage';
import { PracticeSection } from './components/PracticeSection';
import { ResultSection } from './components/ResultSection';
import { PracticeSentence, RecordingState } from './types';
import { adaptResult, fetchPracticeSentences, API_BASE } from './services/api';
import { PracticeSession, PracticeError, practiceSocketUrl } from './services/practiceSocket';
import { startPcmRecording, pcm16ToWavBlob, PcmRecording, TARGET_SAMPLE_RATE } from './utils/pcmRecorder';

const MAX_RECORDING_SECONDS = 30; // backend hard limit is 60 s; sentences are at most 10 words
const MIN_RECORDING_SECONDS = 0.5;
const COMPLETED_STORAGE_KEY = 'pitchperfect_completed_sentences';

function loadCompletedSentenceIds(): Set<string> {
  try {
    const raw = localStorage.getItem(COMPLETED_STORAGE_KEY);
    if (!raw) return new Set();
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? new Set(parsed.filter((id): id is string => typeof id === 'string')) : new Set();
  } catch {
    return new Set();
  }
}

function friendlyError(error: unknown): string {
  if (error instanceof PracticeError) {
    switch (error.code) {
      case 'connection_failed':
      case 'connection_closed':
        return 'Cannot reach the speech server. Make sure the backend is running, then try again.';
      case 'backend_not_ready':
        return `The speech server is still starting or a model is missing. ${error.message}`;
      case 'no_speech':
        return 'We could not hear any speech. Check your microphone and try again.';
      case 'no_audio':
        return 'No audio was recorded. Please try again.';
      default:
        return error.message;
    }
  }
  return error instanceof Error ? error.message : 'Something went wrong. Please try again.';
}

export default function App() {
  const [sentences, setSentences] = useState<PracticeSentence[]>([]);
  const [sentencesLoading, setSentencesLoading] = useState(false);
  const [sentencesError, setSentencesError] = useState<string | null>(null);
  const [currentSentenceId, setCurrentSentenceId] = useState<string | null>(null);
  const [resultSentence, setResultSentence] = useState<PracticeSentence | null>(null);
  const [resultNotes, setResultNotes] = useState<string[]>([]);
  const [currentView, setCurrentView] = useState<'permission' | 'difficulty' | 'sentences' | 'practice' | 'results'>('permission');
  const [selectedDifficulty, setSelectedDifficulty] = useState<DifficultyLevel | null>(null);
  const [recordingState, setRecordingState] = useState<RecordingState>('idle');
  const [transcript, setTranscript] = useState<string>('');
  const [audioBlobUrl, setAudioBlobUrl] = useState<string | null>(null);
  const [recordedDuration, setRecordedDuration] = useState<number>(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [completedSentenceIds, setCompletedSentenceIds] = useState<Set<string>>(() => loadCompletedSentenceIds());

  const currentSentence = sentences.find((s) => s.id === currentSentenceId) ?? null;

  const sessionRef = useRef<PracticeSession | null>(null);
  const recorderRef = useRef<PcmRecording | null>(null);
  const runRef = useRef(0); // incremented on every start/retry so late async work can detect it is stale
  const recordingTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const audioBlobUrlRef = useRef<string | null>(null);
  const stopRef = useRef<() => void>(() => {});

  const loadSentences = useCallback(async () => {
    setSentencesLoading(true);
    setSentencesError(null);
    try {
      setSentences(await fetchPracticeSentences());
    } catch (error) {
      setSentencesError(
        `Could not load practice sentences from ${API_BASE || 'the backend'}. ${
          error instanceof Error ? error.message : ''
        }`.trim()
      );
    } finally {
      setSentencesLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSentences();
  }, [loadSentences]);

  const clearAudioUrl = () => {
    if (audioBlobUrlRef.current) {
      URL.revokeObjectURL(audioBlobUrlRef.current);
      audioBlobUrlRef.current = null;
    }
    setAudioBlobUrl(null);
  };

  // Stops everything that may be running and invalidates in-flight async work.
  const teardown = useCallback(() => {
    runRef.current += 1;
    if (recordingTimerRef.current) clearInterval(recordingTimerRef.current);
    recordingTimerRef.current = null;
    const recorder = recorderRef.current;
    recorderRef.current = null;
    if (recorder) void recorder.stop().catch(() => {});
    sessionRef.current?.close();
    sessionRef.current = null;
  }, []);

  useEffect(() => () => {
    teardown();
    if (audioBlobUrlRef.current) URL.revokeObjectURL(audioBlobUrlRef.current);
  }, [teardown]);

  const failWith = useCallback(
    (error: unknown) => {
      teardown();
      setErrorMessage(friendlyError(error));
      setRecordingState('idle');
      setRecordedDuration(0);
    },
    [teardown]
  );

  const handleStartRecording = async () => {
    if (!currentSentence) return;
    teardown();
    const run = runRef.current;

    setErrorMessage(null);
    setTranscript('');
    clearAudioUrl();
    setRecordedDuration(0);
    setRecordingState('recording');

    // Live transcript and scoring both come from the local backend over one WebSocket.
    const session = new PracticeSession(practiceSocketUrl(currentSentence.id, API_BASE), {
      onTranscript: (text) => {
        if (runRef.current === run) setTranscript(text);
      },
      onError: (error) => {
        if (runRef.current === run) failWith(error);
      },
    });
    sessionRef.current = session;

    try {
      const recorder = await startPcmRecording((chunk) => session.sendAudio(chunk));
      if (runRef.current !== run) {
        void recorder.stop(); // user retried or left while the mic was starting
        return;
      }
      recorderRef.current = recorder;
    } catch (error) {
      if (runRef.current === run) failWith(error);
      return;
    }

    const startedAt = Date.now();
    recordingTimerRef.current = setInterval(() => {
      const seconds = Math.round((Date.now() - startedAt) / 1000);
      setRecordedDuration(seconds);
      if (seconds >= MAX_RECORDING_SECONDS) stopRef.current();
    }, 500);
  };

  const handleStopRecording = async () => {
    const run = runRef.current;
    const recorder = recorderRef.current;
    const session = sessionRef.current;
    if (recordingTimerRef.current) clearInterval(recordingTimerRef.current);
    recordingTimerRef.current = null;

    if (!recorder || !session) {
      // Stopped before the microphone finished starting: treat as cancel.
      teardown();
      setRecordingState('idle');
      return;
    }
    recorderRef.current = null;

    const pcm = await recorder.stop(); // flushes the last chunk into the socket
    if (runRef.current !== run) return;

    const seconds = pcm.length / TARGET_SAMPLE_RATE;
    if (seconds < MIN_RECORDING_SECONDS) {
      failWith(new Error('That recording was too short. Hold on a bit longer and read the whole sentence.'));
      return;
    }

    session.finish(); // backend now computes the final transcript and scores while the user reviews
    clearAudioUrl();
    const url = URL.createObjectURL(pcm16ToWavBlob(pcm));
    audioBlobUrlRef.current = url;
    setAudioBlobUrl(url);
    setRecordedDuration(Math.round(seconds));
    setRecordingState('recorded');
  };
  stopRef.current = () => void handleStopRecording();

  const handleRetry = () => {
    teardown();
    clearAudioUrl();
    setErrorMessage(null);
    setTranscript('');
    setRecordedDuration(0);
    setRecordingState('idle');
  };

  const handleAnalyze = async () => {
    const session = sessionRef.current;
    if (recordingState !== 'recorded' || !session || !currentSentence) return;
    const run = runRef.current;
    setRecordingState('analyzing');
    try {
      const result = await session.result;
      if (runRef.current !== run) return;
      const assessment = adaptResult(result, currentSentence);
      if (assessment.overallScore > 80) {
        setCompletedSentenceIds((prev) => {
          if (prev.has(currentSentence.id)) return prev;
          const next = new Set(prev);
          next.add(currentSentence.id);
          try {
            localStorage.setItem(COMPLETED_STORAGE_KEY, JSON.stringify(Array.from(next)));
          } catch {
            // ignore storage quota errors
          }
          return next;
        });
      }
      setResultSentence({
        ...currentSentence,
        overallScore: assessment.overallScore,
        correctCount: assessment.correctWordCount,
        incorrectCount: assessment.incorrectWordCount,
        words: assessment.words,
      });
      setResultNotes(assessment.warnings);
      setRecordingState('result');
      setCurrentView('results');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (error) {
      if (runRef.current !== run) return;
      failWith(error); // no fake scores: tell the user what failed
    }
  };

  const handleSelectSentence = (sentence: PracticeSentence) => {
    handleRetry();
    setCurrentSentenceId(sentence.id);
    setCurrentView('practice');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handlePracticeAgain = () => {
    handleRetry();
    setCurrentView('practice');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleAllowMicrophone = () => {
    setSelectedDifficulty(null);
    setCurrentView('difficulty');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleSelectDifficulty = (difficulty: DifficultyLevel) => {
    setSelectedDifficulty(difficulty);
    setCurrentView('sentences');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleNavigateHome = () => {
    if (currentView === 'permission') return;
    handleRetry();
    setSelectedDifficulty(null);
    setCurrentView('difficulty');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleBackToSentences = () => {
    handleRetry();
    setCurrentView(selectedDifficulty ? 'sentences' : 'difficulty');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen bg-[#131f24] flex flex-col font-sans text-white overflow-x-hidden">
      {currentView !== 'permission' && <Header onNavigateHome={handleNavigateHome} />}

      <main className="flex-1 w-full px-6 sm:px-8">
        {currentView === 'permission' && (
          <MicrophonePermissionPage onAllow={handleAllowMicrophone} />
        )}

        {currentView === 'difficulty' && (
          <DifficultySelectionPage
            loading={sentencesLoading}
            error={sentencesError}
            onReload={loadSentences}
            onSelectDifficulty={handleSelectDifficulty}
          />
        )}

        {currentView === 'sentences' && selectedDifficulty && (
          <SentenceOptionPage
            difficulty={selectedDifficulty}
            sentences={sentences}
            completedIds={completedSentenceIds}
            loading={sentencesLoading}
            error={sentencesError}
            onReload={loadSentences}
            onBackToDifficulty={handleNavigateHome}
            onSelectSentence={handleSelectSentence}
          />
        )}

        {currentView === 'practice' && currentSentence && (
          <PracticeSection
            sentence={currentSentence}
            recordingState={recordingState}
            onStartRecording={handleStartRecording}
            onStopRecording={handleStopRecording}
            onRetry={handleRetry}
            onAnalyze={handleAnalyze}
            onBackToSentences={handleBackToSentences}
            transcript={transcript}
            audioBlobUrl={audioBlobUrl}
            recordedDuration={recordedDuration}
            errorMessage={errorMessage}
          />
        )}

        {currentView === 'results' && resultSentence && (
          <ResultSection
            sentence={resultSentence}
            audioBlobUrl={audioBlobUrl}
            notes={resultNotes}
            onPracticeAgain={handlePracticeAgain}
            onBackToSentences={handleBackToSentences}
          />
        )}
      </main>
    </div>
  );
}
