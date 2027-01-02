import { Component, computed, inject, input, output } from '@angular/core';
import { MatButton } from '@angular/material/button';
import { MatFormField, MatHint, MatLabel } from '@angular/material/form-field';
import { MatInput } from '@angular/material/input';
import { Picture, Verdict } from '../set/backend';
import { SetStore } from '../set/set-store';
import { stateLabel } from './state-label';

/** Where a person decides about the result they are looking at. */
@Component({
  selector: 'phr-verdict-panel',
  imports: [MatButton, MatFormField, MatHint, MatInput, MatLabel],
  host: { class: 'flex flex-col gap-3 overflow-y-auto p-4' },
  template: `
    <p role="status" style="font: var(--mat-sys-title-medium)">{{ state() }}</p>
    @if (picture().changed_since_approval) {
      <p class="text-muted" i18n>You approved an earlier result. This one is new.</p>
    }
    @if (picture().note; as note) {
      <p class="text-muted">{{ note }}</p>
    }
    @if (open()) {
      <button matButton="filled" [disabled]="!visible()" (click)="decide('approved')" i18n>
        Approve
      </button>
      <mat-form-field appearance="outline" subscriptSizing="dynamic">
        <mat-label i18n>What should change?</mat-label>
        <textarea
          matInput
          rows="4"
          [value]="draft()"
          (input)="store.setDraft(picture().id, text.value)"
          #text
        ></textarea>
        <mat-hint i18n>Needed to decline</mat-hint>
      </mat-form-field>
      <button
        matButton="outlined"
        [disabled]="!visible() || !draft().trim()"
        (click)="decide('rework')"
        i18n
      >
        Decline
      </button>
      <button matButton (click)="decide('original-kept')" i18n>Use original</button>
    } @else if (picture().decided) {
      <button matButton="outlined" (click)="store.reopen(picture())" i18n>Undo decision</button>
    }
  `,
})
export class VerdictPanel {
  readonly picture = input.required<Picture>();
  /** the result is on the screen: nobody decides about one they have not seen */
  readonly visible = input.required<boolean>();
  /** a verdict was saved */
  readonly decided = output();
  protected readonly store = inject(SetStore);
  protected readonly draft = computed(() => this.store.draft(this.picture().id));
  protected readonly state = computed(() => stateLabel(this.picture()));
  protected readonly open = computed(() => this.picture().state === 'to-review');

  protected async decide(verdict: Verdict): Promise<void> {
    const picture = this.picture();
    const note = verdict === 'rework' ? this.draft() : null;
    const saved = await this.store.judge(picture, verdict, note);
    // the user may have gone on already
    if (saved && this.picture().id === picture.id) this.decided.emit();
  }
}
