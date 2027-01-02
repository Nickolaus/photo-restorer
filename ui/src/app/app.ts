import { Component, inject } from '@angular/core';
import { Router, RouterOutlet } from '@angular/router';
import { MatButton } from '@angular/material/button';
import { RunBar } from './set/run-bar';
import { SetStore } from './set/set-store';

@Component({
  selector: 'phr-root',
  imports: [MatButton, RouterOutlet, RunBar],
  host: { class: 'flex h-dvh flex-col' },
  template: `
    @if (store.opened(); as set) {
      <header
        class="flex flex-wrap items-center gap-x-4 gap-y-2 border-0 border-b border-solid border-line bg-surface-low px-4 py-2"
      >
        <h1 class="truncate" style="font: var(--mat-sys-title-medium)">{{ set.name }}</h1>
        <button matButton [disabled]="store.busy()" (click)="change()" i18n>
          Open another set
        </button>
        <phr-run-bar class="ml-auto" />
      </header>
    }
    @if (store.error(); as error) {
      <p class="bg-surface-high px-4 py-2 text-error" role="alert">{{ error }}</p>
    }
    <main class="min-h-0 flex-1"><router-outlet /></main>
  `,
})
export class App {
  protected readonly store = inject(SetStore);
  private readonly router = inject(Router);

  constructor() {
    void this.store.reopenSet().then((open) => open && this.toReview());
  }

  protected async change(): Promise<void> {
    if (await this.store.choose()) await this.toReview();
  }

  private toReview(): Promise<boolean> {
    return this.router.navigate(['/review']);
  }
}
