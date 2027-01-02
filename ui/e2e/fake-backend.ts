import { Page } from '@playwright/test';
import type { Changes, Picture } from '../src/app/set/backend';

/** What the tests can do with the program behind the page. */
export interface Fake {
  /** Give the next `count` waiting pictures a result. */
  finish(count: number): void;
  /** Report all pictures again without a change, as a run does with those that are up to date. */
  report(): void;
  /** The files of the pictures cannot be read for now. */
  missing: boolean;
  /** A run does not get to its pictures for now. */
  slowStart: boolean;
  /** Change one picture. */
  change(id: string, to: Partial<Picture>): void;
  /** Verdicts are only saved after this. */
  verdicts: Promise<void> | undefined;
}

declare global {
  interface Window {
    fake: Fake;
    __TAURI_INTERNALS__: unknown;
  }
}

/** Stands in for the commands of the Tauri program. */
export async function fakeBackend(
  page: Page,
  total: number,
  finished: number,
  warnings: string[] = [],
): Promise<void> {
  await page.addInitScript(
    ([total, finished, warnings]) => {
      interface Args {
        since: number;
        id: string;
        verdict: Picture['state'];
        note: string | null;
      }
      const change = (id: string, to: Partial<Picture>) => {
        revision++;
        Object.assign(
          pictures.find((p) => p.id === id)!,
          to,
          { revision },
        );
      };
      let revision = 1;
      const pictures: Picture[] = Array.from({ length: total }, (_, i) => ({
        id: `p${i}`,
        path: `Box ${Math.floor(i / 100)}/${String(i).padStart(4, '0')}.jpg`,
        state: 'waiting',
        warnings,
        error: null,
        version: null,
        decided: false,
        note: null,
        changed_since_approval: false,
        adjusted: false,
        revision,
      }));
      // results do not come in the order of the list
      const order = pictures.map((_, i) => (i * 7) % total);
      const run: Changes['run'] = {
        active: false,
        starting: false,
        stopping: false,
        started: null,
        images: total,
        settled: 0,
        failed: 0,
        working_on: {},
        ended: false,
        interrupted: false,
        stopped: null,
      };
      const finish = (count: number) => {
        revision++;
        for (const p of pictures.filter((p) => p.decided && p.state === 'waiting'))
          Object.assign(p, { state: 'original-kept', revision });
        for (const i of order.splice(0, count)) {
          Object.assign(pictures[i], { state: 'to-review', version: 'v1', revision });
          run.settled++;
        }
      };
      finish(finished);
      const commands: Record<string, (args: Args) => unknown> = {
        reopen_set: () => null,
        choose_set: () => ({ name: 'Slides 1974', config: 'config.toml' }),
        changes: ({ since }) => ({
          revision,
          pictures: pictures.filter((p) => p.revision > since),
          run: { ...run, starting: run.active && window.fake.slowStart },
          broken_off: false,
          problem: null,
        }),
        detail: () => {
          if (window.fake.missing) throw new Error('no such file');
          return { width: 4000, height: 3000, tile_size: 512, max_level: 12 };
        },
        // the next run exports the original
        judge: ({ id, verdict, note }) =>
          change(id, {
            state: verdict === 'original-kept' ? 'waiting' : verdict,
            decided: true,
            note,
          }),
        reopen: ({ id }) => change(id, { state: 'to-review', decided: false, note: null }),
        start_run: () => void Object.assign(run, { active: true, ended: false }),
        stop_run: () => void Object.assign(run, { active: false, ended: true, interrupted: true }),
      };
      const report = () => {
        revision++;
        for (const p of pictures) p.revision = revision;
      };
      window.fake = {
        finish,
        report,
        change,
        missing: false,
        slowStart: false,
        verdicts: undefined,
      };
      window.__TAURI_INTERNALS__ = {
        // as in the program, nothing of the page can be shared with the answer
        invoke: async (name: string, args: Args) => {
          if (name === 'judge') await window.fake.verdicts;
          return structuredClone(commands[name](args));
        },
        convertFileSrc: (path: string) => `http://phr.localhost/${path}`,
      };
    },
    [total, finished, warnings] as const,
  );
  // green grows from left to right, which tells the place in a tile
  const svg = (red: number, blue: number) =>
    `<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512"><linearGradient id="g"><stop stop-color="rgb(${red} 0 ${blue})"/><stop offset="1" stop-color="rgb(${red} 200 ${blue})"/></linearGradient><rect width="512" height="512" fill="url(#g)"/></svg>`;
  await page.route('http://phr.localhost/**', (route) =>
    route.fulfill({
      contentType: 'image/svg+xml',
      body: route.request().url().includes('/before') ? svg(160, 48) : svg(48, 160),
    }),
  );
}

export async function openSet(page: Page): Promise<void> {
  await page.goto('index.html');
  await page.getByRole('button', { name: 'Choose config.toml' }).click();
}
