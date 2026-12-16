import React, { useEffect, useRef, useState } from 'react';
import { requestMicrophone } from '../utils/pcmRecorder';

interface MicrophonePermissionPageProps {
  onAllow: () => void;
}

export const MicrophonePermissionPage: React.FC<MicrophonePermissionPageProps> = ({
  onAllow,
}) => {

  const canvasLeftRef = useRef<HTMLCanvasElement | null>(null);
  const canvasRightRef = useRef<HTMLCanvasElement | null>(null);
  const animationFrameRef = useRef<number | null>(null);

  useEffect(() => {
    const handleResize = () => {
      const dpr = window.devicePixelRatio || 1;
      for (const canvas of [canvasLeftRef.current, canvasRightRef.current]) {
        if (!canvas) continue;
        const rect = canvas.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          canvas.width = Math.round(rect.width * dpr);
          canvas.height = Math.round(rect.height * dpr);
        }
      }
    };

    handleResize();
    window.addEventListener('resize', handleResize);

    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(handleResize);
      if (canvasLeftRef.current) observer.observe(canvasLeftRef.current);
      if (canvasRightRef.current) observer.observe(canvasRightRef.current);
    }

    return () => {
      window.removeEventListener('resize', handleResize);
      if (observer) observer.disconnect();
    };
  }, []);

  useEffect(() => {
    let phase = 0;

    const drawWave = (canvas: HTMLCanvasElement | null, isLeft: boolean) => {
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const width = canvas.width;
      const height = canvas.height;
      const centerY = height / 2;
      const dpr = window.devicePixelRatio || 1;

      ctx.clearRect(0, 0, width, height);

      ctx.strokeStyle = '#ffc800';
      ctx.lineWidth = 3.5 * dpr;
      ctx.lineCap = 'round';
      ctx.beginPath();

      const volume = 0.72;
      for (let x = 0; x <= width; x += 2) {
        const normalizedX = width > 0 ? x / width : 0;
        const envelope = isLeft
          ? 0.35 + 0.65 * Math.sin(normalizedX * Math.PI * 0.8 + 0.2)
          : 0.35 + 0.65 * Math.sin((1 - normalizedX) * Math.PI * 0.8 + 0.2);

        const wave =
          Math.sin(phase + (isLeft ? -x : x) * 0.045) * 0.6 +
          Math.cos(phase * 1.3 + x * 0.025) * 0.4;
        const y = centerY + wave * (height * 0.38 * volume) * envelope;

        if (x === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    };

    const render = () => {
      drawWave(canvasLeftRef.current, true);
      drawWave(canvasRightRef.current, false);
      phase += 0.065;
      animationFrameRef.current = requestAnimationFrame(render);
    };

    render();

    return () => {
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
      }
    };
  }, []);

  const [error, setError] = useState<string | null>(null);

  const handleAllowClick = async () => {
    setError(null);
    try {
      const stream = await requestMicrophone();
      stream.getTracks().forEach((t) => t.stop());
      onAllow();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not open the microphone.');
    }
  };

  return (
    <div className="min-h-screen w-full flex flex-col items-center justify-center py-8 text-center">
      <div className="w-full flex flex-col items-center gap-8">
        {/* Full-width row: Left continuous sound wave --- Hero Title & Subtitle --- Right continuous sound wave */}
        <div className="-mx-6 sm:-mx-8 w-[calc(100%+3rem)] sm:w-[calc(100%+4rem)] flex items-center justify-center gap-3 sm:gap-6 overflow-hidden">
          <div className="flex-1 min-w-[32px] h-28 flex items-center overflow-hidden">
            <canvas ref={canvasLeftRef} className="w-full h-24 block" />
          </div>

          <div className="shrink-0 max-w-[78vw] sm:max-w-xl px-2 flex flex-col items-center gap-2.5">
            <h1 className="text-4xl sm:text-5xl md:text-6xl font-black text-white tracking-tight leading-tight">
              Welcome to Pitch<span className="text-[#ffc800]">Perfect</span>
            </h1>
            <p className="text-lg sm:text-xl md:text-2xl font-bold text-[#ffc800] tracking-wide">
              Perfect Your Pitch
            </p>
          </div>

          <div className="flex-1 min-w-[32px] h-28 flex items-center overflow-hidden">
            <canvas ref={canvasRightRef} className="w-full h-24 block" />
          </div>
        </div>

        {/* Microphone Permission Description */}
        <div className="max-w-md w-full px-4 flex flex-col items-center gap-3">
          <p className="text-sm sm:text-base text-[#afbbcf] font-medium leading-relaxed">
            PitchPerfect needs access to your microphone to listen to your speech and analyze your pronunciation.
          </p>
        </div>

        {error && (
          <p role="alert" className="text-sm font-bold text-[#ff4b4b] px-4">{error}</p>
        )}

        {/* Single Action Button: Allow */}
        <div className="w-full flex justify-center pt-1">
          <button
            type="button"
            onClick={handleAllowClick}
            className="min-w-[240px] sm:min-w-[280px] px-8 py-4 rounded-2xl text-sm sm:text-base font-black uppercase tracking-wider bg-[#ffc800] hover:bg-[#e5b400] text-[#131f24] border-b-6 border-[#cc9f00] active:translate-y-1.5 active:border-b-2 cursor-pointer transition-all shadow-2xl flex items-center justify-center gap-2.5"
          >
            <span>Allow</span>
          </button>
        </div>
      </div>
    </div>
  );
};
