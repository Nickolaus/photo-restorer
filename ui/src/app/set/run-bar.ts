import { Component, computed, inject } from '@angular/core';
import { MatButton } from '@angular/material/button';
import { MatIcon } from '@angular/material/icon';
import { MatProgressBar } from '@angular/material/progress-bar';
import { SetStore } from './set-store';

/** Starts and stops the run and tells how far it is. */
@Component({
  selector: 'phr-run-bar',
  imports: [MatButton, MatIcon, MatProgressBar],
  host: { class: 'flex flex-wrap items-center gap-3' },
  template: `
    <p role="status">{{ status() }}</p>
    @if (run()?.active) {
      <div class="w-48">
        <mat-progress-bar aria-label="Progress of the run" i18n-aria-label [value]="percent()" />
      </div>
      @if (!run()?.starting) {
        <span class="tabular-nums">{{ run()?.settled }} / {{ run()?.images }}</span>
      }
      <button
        matButton="outlined"
        [disabled]="store.busy() || run()?.stopping"
        (click)="store.stopRun()"
      >
        <mat-icon svgIcon="stop" /><ng-container i18n>Stop</ng-container>
      </button>
    } @else {
      <button
        matButton="filled"
        [disabled]="store.busy() || !store.total()"
        (click)="store.startRun()"
      >
        <mat-icon svgIcon="play" /><ng-container i18n>Restore</ng-container>
      </button>
    }
  `,
})
export class RunBar {
  protected readonly store = inject(SetStore);
  protected readonly run = this.store.run;
  protected readonly percent = computed(() => {
    const run = this.run();
    return run?.images ? (100 * run.settled) / run.images : 0;
  });

  protected readonly status = computed(() => {
    const run = this.run();
    const problem = this.store.problem();
    if (run?.stopping) return $localize`Stopping after the pictures in progress`;
    if (run?.starting) return $localize`Starting`;
    if (run?.active) return $localize`Restoring`;
    if (problem) return $localize`The run could not start: ${problem}:problem:`;
    if (run?.stopped) return $localize`Stopped: ${run.stopped}:reason:`;
    if (this.store.brokenOff())
      return $localize`The last run broke off. Finished pictures are kept.`;
    const waiting = this.store.waiting();
    const toReview = this.store.toReview();
    if (waiting)
      return $localize`${waiting}:count: of ${this.store.total()}:total: pictures wait for a result`;
    if (toReview) return $localize`${toReview}:count: to review`;
    return $localize`All pictures are decided or failed`;
  });
}
