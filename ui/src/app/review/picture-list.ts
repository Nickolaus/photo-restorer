import { Component, inject } from '@angular/core';
import { SetStore } from '../set/set-store';
import { NewResults } from './new-results';
import { PictureRow } from './picture-row';
import { Row, VirtualList } from './virtual-list';

/** All pictures with a result, one below the other. */
@Component({
  selector: 'phr-picture-list',
  imports: [NewResults, PictureRow, Row, VirtualList],
  host: { class: 'flex h-full flex-col' },
  template: `
    @if (store.list().length || store.fresh()) {
      <div class="flex min-h-12 items-center gap-4 px-4 py-1">
        <h2 style="font: var(--mat-sys-title-small)" i18n>
          {store.list().length, plural, =1 {1 picture} other {{{ store.list().length }} pictures}}
        </h2>
        <phr-new-results class="ml-auto" />
      </div>
      <phr-virtual-list
        class="min-h-0 flex-1"
        label="Pictures"
        i18n-label
        [rowHeight]="20"
        [start]="store.current()"
      >
        <ng-template [phrRow]="store.list()" let-picture>
          <phr-picture-row [picture]="picture" />
        </ng-template>
      </phr-virtual-list>
    } @else {
      <p class="m-auto p-6 text-muted" i18n>
        No results yet. Start with Restore: pictures appear here as soon as they are finished.
      </p>
    }
  `,
})
export class PictureList {
  protected readonly store = inject(SetStore);
}
