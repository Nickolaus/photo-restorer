import { inject } from '@angular/core';
import { CanActivateFn, Router, Routes } from '@angular/router';
import { SetStore } from './set/set-store';

const needsSet: CanActivateFn = () =>
  inject(SetStore).opened() ? true : inject(Router).parseUrl('/');

export const routes: Routes = [
  {
    path: '',
    pathMatch: 'full',
    loadComponent: () => import('./start/start').then((m) => m.Start),
  },
  {
    path: 'review',
    canActivate: [needsSet],
    loadComponent: () => import('./review/picture-list').then((m) => m.PictureList),
  },
  {
    path: 'review/:id',
    canActivate: [needsSet],
    loadComponent: () => import('./review/picture-page').then((m) => m.PicturePage),
  },
  { path: '**', redirectTo: '' },
];
