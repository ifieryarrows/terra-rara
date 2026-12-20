import type { CuprumMood, CuprumDataState, CuprumDirection, CuprumIntent, CuprumVoiceContext, CuprumVoiceRuntime, CuprumBriefing, CuprumTelemetrySnapshot } from '../utils/cuprumVoice';
import type { CuprumBearExhaustionStage, CuprumChoice, CuprumContext, CuprumIdleLine, CuprumRuntime, CuprumStory, ResolvedCuprumNode } from '../utils/cuprumDialogue';
import type { CommentaryResponse, ExplainRecent, TFTAnalysisResponse } from '../types';

export interface CuprumLocalePack {
  months: readonly string[];
  sparkBase: Record<CuprumMood, string>;
  directionWords: Record<Exclude<CuprumDirection, 'unknown'>, string>;
  directionSentences: Record<CuprumDirection, string>;
  shareWords: readonly string[];
  shareWhisper: string;
  cleanFeatureLabel: (label: string | null | undefined, feature: string | null | undefined) => string;
  signalPhrase: (label: string | null | undefined, category: string | null | undefined, feature?: string | null) => string;
  riskClause: (text: string) => string;
  opportunityClause: (text: string) => string;
  safeTrait: (description: string | null | undefined) => string;
  synthesisClause: (text: string) => string;
  horizonPhrase: (label: string | null) => string | null;
  memoryPhrase: (month: string) => string;
  directionFromFallback: () => string;
  dataStateReply: (intent: CuprumIntent, dataState: CuprumDataState) => string;
  balanceSentence: (ctx: CuprumVoiceContext, briefing: CuprumBriefing) => string | null;
  composeReply: (intent: CuprumIntent, ctx: CuprumVoiceContext, runtime: CuprumVoiceRuntime) => string;
  synthesizeCommentary: (telemetry: CuprumTelemetrySnapshot, mood: CuprumMood, stance: 'BULLISH' | 'BEARISH' | 'NEUTRAL', tftAnalysis: TFTAnalysisResponse | null) => Pick<NonNullable<CommentaryResponse['sections']>, 'synthesis' | 'xai_brief' | 'risks'>;
  stories: readonly CuprumStory[];
  bullHeatedStories: readonly CuprumStory[];
  idleMoodLines: Record<CuprumMood, readonly CuprumIdleLine[]>;
  idleGeneralLines: readonly CuprumIdleLine[];
  idleBondLines: readonly CuprumIdleLine[];
  idleDataLines: Record<Exclude<CuprumDataState, 'ready'>, readonly CuprumIdleLine[]>;
  bearExhaustionSpeech: Record<Exclude<CuprumBearExhaustionStage, 'normal'>, string>;
  bearExhaustionAction: Record<Exclude<CuprumBearExhaustionStage, 'normal'>, string>;
  resolveNode: (nodeId: string, ctx: CuprumContext, runtime: CuprumRuntime) => ResolvedCuprumNode | null;
  getIdleLineText: (id: string) => string | null;
  localizeChoices?: (choices: CuprumChoice[]) => CuprumChoice[];
  monthFromDate?: (date: string | null | undefined) => string | null;
  relativeChangeFallback?: (recent: ExplainRecent | null | undefined) => number | null;
}

let trPack: CuprumLocalePack | null = null;
let inFlightTr: Promise<void> | null = null;

export function registerCuprumTrPack(pack: CuprumLocalePack): void {
  trPack = pack;
}

export function getCuprumTrPack(): CuprumLocalePack | null {
  return trPack;
}

export function isCuprumLocaleLoaded(locale: 'en' | 'tr'): boolean {
  return locale === 'en' || trPack !== null;
}

export function loadCuprumLocale(locale: 'en' | 'tr'): Promise<void> {
  if (isCuprumLocaleLoaded(locale)) return Promise.resolve();
  if (inFlightTr) return inFlightTr;
  inFlightTr = import('./locales/cuprum-tr')
    .then((mod) => {
      registerCuprumTrPack(mod.CUPRUM_TR_PACK);
    })
    .finally(() => {
      inFlightTr = null;
    });
  return inFlightTr;
}
