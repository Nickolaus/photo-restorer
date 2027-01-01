import { Service } from '@angular/core';
import { convertFileSrc, invoke } from '@tauri-apps/api/core';

export type PictureState = 'waiting' | 'to-review' | 'failed';
export type Side = 'before' | 'after';

export interface Picture {
  id: string;
  path: string;
  state: PictureState;
  warnings: string[];
  error: string | null;
  version: string | null;
  revision: number;
}

export interface RunState {
  active: boolean;
  /** it has not told anything about its pictures yet */
  starting: boolean;
  stopping: boolean;
  started: string | null;
  images: number;
  settled: number;
  failed: number;
  working_on: Record<string, string>;
  ended: boolean;
  interrupted: boolean;
  stopped: string | null;
}

export interface Changes {
  revision: number;
  pictures: Picture[];
  run: RunState;
  broken_off: boolean;
  problem: string | null;
}

export interface Detail {
  width: number;
  height: number;
  tile_size: number;
  max_level: number;
}

export interface Opened {
  name: string;
  config: string;
}

/** The commands of the program behind the page, see `crates/phr-desktop/src/main.rs`. */
@Service()
export class Backend {
  private readonly pictures = convertFileSrc('', 'phr');

  reopenSet(): Promise<Opened | null> {
    return invoke('reopen_set');
  }

  chooseSet(): Promise<Opened | null> {
    return invoke('choose_set');
  }

  changes(since: number): Promise<Changes> {
    return invoke('changes', { since });
  }

  detail(id: string): Promise<Detail> {
    return invoke('detail', { id });
  }

  startRun(): Promise<void> {
    return invoke('start_run');
  }

  stopRun(): Promise<void> {
    return invoke('stop_run');
  }

  thumbnail(picture: Picture, side: Side): string {
    return `${this.pictures}thumbnail/${picture.id}/${picture.version}/${side}`;
  }

  /** Address of the tiles of one side; level, column and row follow. */
  tiles(picture: Picture, side: Side): string {
    return `${this.pictures}tile/${picture.id}/${picture.version}/${side}`;
  }
}
