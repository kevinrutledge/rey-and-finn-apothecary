import { useEffect, useRef, useState } from "react";

import type { DogName, DogStatus } from "../types";
import {
  DOG_HOTSPOTS,
  HEARTH_FRAME_DURATIONS_MS,
  NATIVE_HEIGHT,
  NATIVE_WIDTH,
  drawCornerReticle,
  drawCrateSniffCue,
  drawDogBreath,
  drawDogEarPerk,
  drawDogEyesState,
  drawEmoteBubble,
  drawFinnTailWag,
  drawHearthFlicker,
  drawReyTailWag,
  drawTreatBiscuit,
  emoteForActionAndMood,
  type DogReactionPulse,
} from "./shopSprites";

interface ShopCanvasProps {
  rey: DogStatus;
  finn: DogStatus;
  hoveredDog: DogName | null;
  focusedDog: DogName | null;
  activePulse: DogReactionPulse | null;
  paused: boolean;
  inView: boolean;
}

const REACTION_DURATION_MS = 1900;

export function ShopCanvas({
  rey,
  finn,
  hoveredDog,
  focusedDog,
  activePulse,
  paused,
  inView,
}: ShopCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const baseImageRef = useRef<HTMLImageElement | null>(null);
  const [imageReady, setImageReady] = useState(false);
  const [reducedMotion, setReducedMotion] = useState<boolean>(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return false;
    }
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  });

  // Track prefers-reduced-motion dynamically without reloading.
  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return;
    }
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = (ev: MediaQueryListEvent) => setReducedMotion(ev.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  // Load locked 480x270 lossless PNG-8 once into memory.
  useEffect(() => {
    const img = new Image();
    img.decoding = "sync";
    img.onload = () => {
      baseImageRef.current = img;
      setImageReady(true);
    };
    img.src = "/art/shop-floor.png";
  }, []);

  // Keep latest reactive props in a ref so the canvas rAF loop triggers zero React re-renders.
  const stateRef = useRef({
    rey,
    finn,
    hoveredDog,
    focusedDog,
    activePulse,
    paused,
    inView,
    reducedMotion,
  });
  stateRef.current = {
    rey,
    finn,
    hoveredDog,
    focusedDog,
    activePulse,
    paused,
    inView,
    reducedMotion,
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let ctx: CanvasRenderingContext2D | null = null;
    try {
      ctx = canvas.getContext("2d");
    } catch {
      return;
    }
    if (!ctx) return;
    const context = ctx;

    let rafId = 0;
    let hearthFrame = 0;
    let hearthAccum = 0;
    let lastTs = performance.now();

    function drawFrame(now: number) {
      const s = stateRef.current;
      context.imageSmoothingEnabled = false;
      const baseImg = baseImageRef.current;
      if (baseImg) {
        context.drawImage(baseImg, 0, 0, NATIVE_WIDTH, NATIVE_HEIGHT);
      } else {
        context.clearRect(0, 0, NATIVE_WIDTH, NATIVE_HEIGHT);
        return;
      }

      const freezeAmbient = s.paused || s.reducedMotion;

      // 1. Ambient fireplace flicker (irregular 4-frame rhythm, bottom log rows strictly anchored).
      if (!freezeAmbient) {
        drawHearthFlicker(context, hearthFrame);
      }

      // 2. Calm coprime breathing & occasional blinks (2.9s Rey vs 4.3s Finn -> never in lockstep).
      if (!freezeAmbient) {
        const reyBreathPhase = (now % 2900) / 2900;
        const finnBreathPhase = (now % 4300) / 4300;
        drawDogBreath(context, "rey", reyBreathPhase > 0.55 && reyBreathPhase < 0.85);
        drawDogBreath(context, "finn", finnBreathPhase > 0.58 && finnBreathPhase < 0.86);

        const reyBlink = now % 4700 > 4520;
        const finnBlink = now % 5300 > 5100;
        if (reyBlink) drawDogEyesState(context, "rey", "blink");
        if (finnBlink) drawDogEyesState(context, "finn", "blink");
      }

      // 3. Evaluate active interruptible 1.9s reaction pulse.
      const pulse = s.activePulse;
      const pulseElapsed = pulse ? now - pulse.startedAt : Number.POSITIVE_INFINITY;
      const pulseActive = pulse !== null && pulseElapsed >= 0 && pulseElapsed < REACTION_DURATION_MS;
      // 8 fps peak step index (125ms per frame)
      const pulseStep = pulseActive ? Math.floor(pulseElapsed / 125) : 0;

      // 4. Rey state & playful reactions.
      const reyReacting = pulseActive && pulse.dog === "rey";
      const reyExcited =
        (reyReacting && (pulse.action === "pet" || pulse.action === "give_treat")) ||
        s.rey.mood === "happy_wags" ||
        s.rey.mood === "greeting_door" ||
        s.rey.mood === "scrounging_crates";

      if (reyExcited) {
        drawDogEyesState(context, "rey", "excited");
      }

      if (reyReacting && !s.reducedMotion) {
        if (pulse.action === "pet") {
          drawReyTailWag(context, (pulseStep % 2) + 1);
        } else if (pulse.action === "give_treat") {
          drawReyTailWag(context, pulseStep % 3);
          drawTreatBiscuit(context, "rey", pulseStep % 7);
        } else if (pulse.action === "command_stay" && s.rey.mood === "scrounging_crates") {
          drawCrateSniffCue(context, pulseStep);
        }
      } else if (!freezeAmbient && (s.rey.mood === "happy_wags" || s.rey.mood === "greeting_door")) {
        const wagTick = Math.floor(now / 260) % 4;
        drawReyTailWag(context, wagTick === 1 ? 1 : wagTick === 3 ? 2 : 0);
      }

      if (!freezeAmbient && s.rey.mood === "scrounging_crates") {
        drawCrateSniffCue(context, Math.floor(now / 320));
      }

      // 5. Finn state & loyal elder reactions.
      const finnReacting = pulseActive && pulse.dog === "finn";
      if (finnReacting && !s.reducedMotion) {
        if (pulse.action === "pet") {
          drawFinnTailWag(context, (pulseStep % 2) + 1);
        } else if (pulse.action === "give_treat") {
          drawFinnTailWag(context, pulseStep % 3);
          drawTreatBiscuit(context, "finn", pulseStep % 7);
        }
      } else if (!freezeAmbient && s.finn.mood === "happy_wags") {
        const wagTick = Math.floor(now / 340) % 4;
        drawFinnTailWag(context, wagTick === 1 ? 1 : 0);
      }

      // 6. Ear perk on hover/focus or alert/obedient moods.
      const reyHoverOrFocus = s.hoveredDog === "rey" || s.focusedDog === "rey";
      const finnHoverOrFocus = s.hoveredDog === "finn" || s.focusedDog === "finn";
      drawDogEarPerk(
        context,
        "rey",
        reyHoverOrFocus || s.rey.mood === "greeting_door" || s.rey.mood === "obedient_sit",
      );
      drawDogEarPerk(
        context,
        "finn",
        finnHoverOrFocus || s.finn.mood === "obedient_sit" || s.finn.mood === "watchful_space",
      );

      // 7. Crisp pixel-art RPG emote bubble on active reactions (or static keyframe under reduced-motion).
      const bobPx = s.reducedMotion ? 0 : pulseStep % 4 < 2 ? 0 : -1;
      if (reyReacting) {
        const emote = emoteForActionAndMood(pulse.action, s.rey.mood);
        if (emote) drawEmoteBubble(context, 102, 200, emote, bobPx);
      } else if (s.rey.mood === "scrounging_crates") {
        drawEmoteBubble(context, 102, 200, "mischief", 0);
      }

      if (finnReacting) {
        const emote = emoteForActionAndMood(pulse.action, s.finn.mood);
        if (emote) drawEmoteBubble(context, 304, 194, emote, bobPx);
      } else if (s.finn.mood === "watchful_space") {
        drawEmoteBubble(context, 304, 194, "alert", 0);
      }

      // 8. Diegetic 1px burnished-brass corner reticle when hovering or keyboard-focusing a dog.
      if (reyHoverOrFocus) {
        drawCornerReticle(context, DOG_HOTSPOTS.rey);
      }
      if (finnHoverOrFocus) {
        drawCornerReticle(context, DOG_HOTSPOTS.finn);
      }
    }

    function tick(now: number) {
      const s = stateRef.current;
      const dt = Math.min(100, Math.max(0, now - lastTs));
      lastTs = now;

      const hidden = typeof document !== "undefined" && document.visibilityState === "hidden";
      if (!hidden && s.inView) {
        if (!s.paused && !s.reducedMotion) {
          hearthAccum += dt;
          const hold = HEARTH_FRAME_DURATIONS_MS[hearthFrame % HEARTH_FRAME_DURATIONS_MS.length];
          if (hearthAccum >= hold) {
            hearthAccum -= hold;
            hearthFrame = (hearthFrame + 1) % HEARTH_FRAME_DURATIONS_MS.length;
          }
        }
        drawFrame(now);
      }
      rafId = window.requestAnimationFrame(tick);
    }

    drawFrame(performance.now());
    rafId = window.requestAnimationFrame(tick);

    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [imageReady, rey, finn, hoveredDog, focusedDog, activePulse, paused, inView, reducedMotion]);

  return (
    <div className="relative h-full w-full">
      {/* Static PNG-8 base serves as zero-flash SSR/jsdom fallback until canvas draws */}
      <img
        src="/art/shop-floor.png"
        width={NATIVE_WIDTH}
        height={NATIVE_HEIGHT}
        decoding="sync"
        alt="16-bit pixel art interior of Rey and Finn's Apothecary showing compact black and tan dapple miniature dachshund Rey on her doorway bed and longer smooth red miniature dachshund Finn on his hearthside bed"
        className={`pixel-crisp block h-full w-full ${imageReady ? "invisible" : "visible"}`}
      />
      <canvas
        ref={canvasRef}
        width={NATIVE_WIDTH}
        height={NATIVE_HEIGHT}
        aria-hidden="true"
        data-paused={paused || reducedMotion ? "true" : "false"}
        data-active-reaction={activePulse ? `${activePulse.dog}:${activePulse.action}` : "idle"}
        className="pixel-crisp pointer-events-none absolute inset-0 block h-full w-full"
      />
    </div>
  );
}
