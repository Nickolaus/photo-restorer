import { computed, inject, Service, signal } from '@angular/core';
import { Backend, Opened, Picture, RunState, Verdict } from './backend';

const POLL_ACTIVE_MS = 1000;
const POLL_IDLE_MS = 3000;
const POLL_STARTING_MS = 250;

/** The open set: its pictures and its run, kept up to date by asking what has changed. */
@Service()
export class SetStore {
  private readonly backend = inject(Backend);
  private revision = 0;
  /** counts the sets that were opened: an answer about the one before is not used */
  private set = 0;
  /** One question after the other: a late answer must not replace a newer one. */
  private asking: Promise<void> = Promise.resolve();
  private opening: Promise<boolean> = Promise.resolve(false);
  private readonly waitingToOpen = signal(0);
  /** A set is being opened. */
  readonly busy = computed(() => this.waitingToOpen() > 0);
  private timer: ReturnType<typeof setTimeout> | undefined;
  private readonly pictures = signal<ReadonlyMap<string, Picture>>(new Map());
  /**
   * Pictures in the list. New results wait until the user asks for them, and those that lose their
   * result in a run stay, so the list never jumps.
   */
  private readonly listed = signal<ReadonlySet<string>>(new Set());

  /** comments that are not sent yet, by picture */
  private readonly drafts = signal<ReadonlyMap<string, string>>(new Map());

  readonly opened = signal<Opened | null>(null);
  readonly run = signal<RunState | null>(null);
  readonly brokenOff = signal(false);
  /** why the last run could not start */
  readonly problem = signal<string | null>(null);
  readonly error = signal<string | null>(null);
  /** the picture to come back to in the list */
  readonly current = signal<string | null>(null);

  private readonly reviewable = computed(() =>
    [...this.pictures().values()].filter((p) => p.version !== null || p.state === 'failed'),
  );
  readonly total = computed(() => this.pictures().size);
  readonly waiting = computed(
    () => [...this.pictures().values()].filter((p) => p.state === 'waiting').length,
  );
  readonly toReview = computed(
    () => this.reviewable().filter((p) => p.state === 'to-review').length,
  );
  readonly list = computed(() =>
    [...this.pictures().values()].filter((p) => this.listed().has(p.id)),
  );
  readonly fresh = computed(() => this.reviewable().filter((p) => !this.listed().has(p.id)).length);

  picture(id: string): Picture | undefined {
    return this.pictures().get(id);
  }

  draft(id: string): string {
    return this.drafts().get(id) ?? '';
  }

  setDraft(id: string, text: string): void {
    this.drafts.update((all) => new Map(all).set(id, text));
  }

  /** Whether the verdict was saved. */
  async judge(picture: Picture, verdict: Verdict, note: string | null): Promise<boolean> {
    const { id, version } = picture;
    const set = this.set;
    const saved = await this.command(() => this.backend.judge(id, verdict, version, note));
    // the user may have written more in the meantime
    if (saved && set === this.set && note === this.draft(id)) this.setDraft(id, '');
    return saved;
  }

  reopen(picture: Picture): Promise<boolean> {
    return this.command(() => this.backend.reopen(picture.id));
  }

  showFresh(): void {
    this.listed.set(new Set(this.reviewable().map((p) => p.id)));
  }

  reopenSet(): Promise<boolean> {
    return this.open(() => this.backend.reopenSet());
  }

  choose(): Promise<boolean> {
    return this.open(() => this.backend.chooseSet());
  }

  startRun(): Promise<boolean> {
    this.problem.set(null);
    return this.command(() => this.backend.startRun());
  }

  stopRun(): Promise<boolean> {
    return this.command(() => this.backend.stopRun());
  }

  /** One set after the other: the one that was asked for last stays, here and in the program. */
  private open(ask: () => Promise<Opened | null>): Promise<boolean> {
    this.waitingToOpen.update((n) => n + 1);
    this.opening = this.opening.then(() => this.openNow(ask));
    return this.opening;
  }

  private async openNow(ask: () => Promise<Opened | null>): Promise<boolean> {
    this.error.set(null);
    try {
      const opened = await ask();
      if (!opened) return false;
      this.set++;
      this.revision = 0;
      this.pictures.set(new Map());
      this.current.set(null);
      this.drafts.set(new Map());
      await this.refresh();
      this.showFresh();
      this.opened.set(opened);
      return true;
    } catch (e) {
      this.error.set(String(e));
      return false;
    } finally {
      this.waitingToOpen.update((n) => n - 1);
    }
  }

  private async command(run: () => Promise<void>): Promise<boolean> {
    const set = this.set;
    this.error.set(null);
    try {
      await run();
      await this.refresh();
      return true;
    } catch (e) {
      if (set === this.set) this.error.set(String(e));
      return false;
    }
  }

  /** Ask for news after the questions before. */
  private refresh(): Promise<void> {
    const asked = this.asking.then(() => this.ask());
    this.asking = asked.catch(() => undefined);
    return asked;
  }

  private async ask(): Promise<void> {
    clearTimeout(this.timer);
    const set = this.set;
    try {
      const changes = await this.backend.changes(this.revision);
      if (set !== this.set) return;
      if (changes.pictures.length) {
        const all = new Map(this.pictures());
        for (const p of changes.pictures) all.set(p.id, p);
        this.pictures.set(all);
      }
      this.revision = changes.revision;
      this.run.set(changes.run);
      this.brokenOff.set(changes.broken_off);
      this.problem.set(changes.problem);
    } finally {
      clearTimeout(this.timer);
      const run = this.run();
      const wait = run?.starting ? POLL_STARTING_MS : run?.active ? POLL_ACTIVE_MS : POLL_IDLE_MS;
      this.timer = setTimeout(() => void this.refresh().catch(() => undefined), wait);
    }
  }
}
