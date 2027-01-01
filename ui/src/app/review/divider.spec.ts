import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideIcons } from '../icons';
import { Divider } from './divider';

describe('Divider', () => {
  let fixture: ComponentFixture<Divider>;
  const handle = () => fixture.nativeElement.querySelector('[role=slider]') as HTMLElement;
  const press = async (key: string, shiftKey = false) => {
    handle().dispatchEvent(new KeyboardEvent('keydown', { key, shiftKey }));
    await fixture.whenStable();
  };

  beforeEach(async () => {
    TestBed.configureTestingModule({ providers: [provideIcons()] });
    fixture = TestBed.createComponent(Divider);
    await fixture.whenStable();
  });

  it('moves with the keyboard and stays inside', async () => {
    await press('ArrowRight');
    await press('ArrowLeft', true);
    expect(handle().getAttribute('aria-valuenow')).toBe('42');
    await press('End');
    await press('ArrowRight');
    expect(handle().getAttribute('aria-valuenow')).toBe('100');
    await press('Home');
    expect(fixture.nativeElement.style.left).toBe('0%');
  });
});
