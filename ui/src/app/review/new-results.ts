import { Component, inject } from '@angular/core';
import { MatButton } from '@angular/material/button';
import { SetStore } from '../set/set-store';

/** New results only enter the list when the user asks for them. */
@Component({
  selector: 'phr-new-results',
  imports: [MatButton],
  template: `
    @if (store.fresh(); as count) {
      <button matButton="tonal" (click)="store.showFresh()" i18n>
        {count, plural, =1 {1 new picture} other {{{ count }} new pictures}} – Load
      </button>
    }
  `,
})
export class NewResults {
  protected readonly store = inject(SetStore);
}
