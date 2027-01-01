import { Component, computed, inject, input, signal } from '@angular/core';
import { MatButton } from '@angular/material/button';
import { MatIcon } from '@angular/material/icon';
import { RouterLink } from '@angular/router';
import { Backend, Picture } from '../set/backend';
import { Divider } from './divider';
import { stateLabel } from './state-label';

/** A picture in the list, with its own line between before and after. */
@Component({
  selector: 'phr-picture-row',
  imports: [Divider, MatButton, MatIcon, RouterLink],
  host: { class: 'flex h-80 gap-5 border-0 border-b border-solid border-line p-4' },
  template: `
    <div class="relative w-3/5 max-w-2xl shrink-0 overflow-hidden bg-black">
      @if (images(); as src) {
        <img class="absolute size-full object-contain" [src]="src.before" alt="Before" i18n-alt />
        <img
          class="absolute size-full object-contain"
          [src]="src.after"
          [style.clip-path]="'inset(0 0 0 ' + split() + '%)'"
          alt="After"
          i18n-alt
        />
        <phr-divider [(value)]="split" />
      }
    </div>
    <div class="flex min-w-0 flex-1 flex-col items-start gap-2 overflow-hidden">
      <h3 class="m-0 max-w-full truncate" style="font: var(--mat-sys-title-medium)">
        {{ picture().path }}
      </h3>
      <p>{{ state() }}</p>
      @if (picture().note; as note) {
        <p class="line-clamp-2 text-muted">{{ note }}</p>
      }
      @if (picture().error; as error) {
        <p class="line-clamp-4 text-error">{{ error }}</p>
      } @else {
        @if (picture().warnings.length) {
          <div
            class="min-h-0 overflow-y-auto"
            role="group"
            tabindex="0"
            aria-label="Warnings"
            i18n-aria-label
          >
            @for (warning of picture().warnings; track $index) {
              <p class="flex items-start gap-2 text-muted">
                <span class="shrink-0"><mat-icon svgIcon="warning" /></span>{{ warning }}
              </p>
            }
          </div>
        }
        <div class="mt-auto shrink-0">
          @if (picture().version) {
            <a
              matButton="outlined"
              [routerLink]="['/review', picture().id]"
              [attr.aria-label]="openLabel()"
              i18n
              >Open large</a
            >
          } @else {
            <p class="text-muted" i18n>Waits for a new result</p>
          }
        </div>
      }
    </div>
  `,
})
export class PictureRow {
  readonly picture = input.required<Picture>();
  protected readonly split = signal(50);
  private readonly backend = inject(Backend);

  protected readonly state = computed(() => stateLabel(this.picture()));

  protected readonly images = computed(() => {
    const p = this.picture();
    if (!p.version) return null;
    return {
      before: this.backend.thumbnail(p, 'before'),
      after: this.backend.thumbnail(p, 'after'),
    };
  });

  protected readonly openLabel = computed(
    () => $localize`Open large: ${this.picture().path}:path:`,
  );
}
