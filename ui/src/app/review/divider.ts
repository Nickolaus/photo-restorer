import { Component, ElementRef, inject, model } from '@angular/core';
import { MatIcon } from '@angular/material/icon';

/**
 * The movable line between before and after, over the picture in the same container. Only the handle
 * can be dragged, so the picture below stays free for moving and scrolling.
 */
@Component({
  selector: 'phr-divider',
  imports: [MatIcon],
  host: {
    class: 'pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white',
    style: 'box-shadow: 0 0 3px #000',
    '[style.left.%]': 'value()',
  },
  template: `
    <div
      role="slider"
      tabindex="0"
      aria-label="Line between before and after"
      i18n-aria-label
      aria-orientation="horizontal"
      aria-valuemin="0"
      aria-valuemax="100"
      [attr.aria-valuenow]="round(value())"
      class="pointer-events-auto absolute top-1/2 left-1/2 grid size-9 -translate-1/2 cursor-ew-resize touch-none place-items-center rounded-full bg-white text-black focus-visible:outline-3 focus-visible:outline-offset-2 focus-visible:outline-accent"
      (pointerdown)="grab($event)"
      (pointermove)="drag($event)"
      (keydown)="key($event)"
    >
      <mat-icon svgIcon="handle" />
    </div>
  `,
})
export class Divider {
  /** position in percent of the width */
  readonly value = model(50);
  protected readonly round = Math.round;
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef).nativeElement;

  protected grab(e: PointerEvent): void {
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    e.stopPropagation();
  }

  protected drag(e: PointerEvent): void {
    if (!(e.currentTarget as HTMLElement).hasPointerCapture(e.pointerId)) return;
    const box = this.host.parentElement!.getBoundingClientRect();
    this.set((100 * (e.clientX - box.left)) / box.width);
  }

  protected key(e: KeyboardEvent): void {
    const step = e.shiftKey ? 10 : 2;
    const to: Record<string, number> = {
      ArrowLeft: this.value() - step,
      ArrowDown: this.value() - step,
      ArrowRight: this.value() + step,
      ArrowUp: this.value() + step,
      Home: 0,
      End: 100,
    };
    if (!(e.key in to)) return;
    this.set(to[e.key]);
    e.preventDefault();
    e.stopPropagation();
  }

  private set(value: number): void {
    this.value.set(Math.min(100, Math.max(0, value)));
  }
}
