import { Component, inject } from '@angular/core';
import { MatButton } from '@angular/material/button';
import { Router } from '@angular/router';
import { SetStore } from '../set/set-store';

@Component({
  selector: 'phr-start',
  imports: [MatButton],
  host: { class: 'grid h-full place-items-center p-6' },
  template: `
    <section class="flex max-w-prose flex-col items-start gap-4">
      <h1 style="font: var(--mat-sys-headline-small)" i18n>Open a set</h1>
      <p class="text-muted" i18n>
        Choose the config.toml of a set. Your originals are only read, never changed.
      </p>
      <button matButton="filled" [disabled]="store.busy()" (click)="open()" i18n>
        Choose config.toml
      </button>
    </section>
  `,
})
export class Start {
  protected readonly store = inject(SetStore);
  private readonly router = inject(Router);

  protected async open(): Promise<void> {
    if (await this.store.choose()) await this.router.navigate(['/review']);
  }
}
