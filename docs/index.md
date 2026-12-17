---
title: Home
hide:
  - navigation
---

<div class="smelter-hero">
  <div class="smelter-mark" aria-hidden="true"><span></span><span></span><span></span></div>
  <h1>Smelter Optimisation</h1>
  <p>Explore how local search groups pots into higher-value crucibles.</p>
  <nav class="smelter-hero-links" aria-label="Get started">
    <a href="installation/">Install the package</a>
    <a href="worked-example/">Work through six pots</a>
  </nav>
</div>

## The problem

The bundled assignment has 51 pots and 17 crucibles, with three pots per
crucible. Each pot has aluminium and iron percentages. Mixing pots changes the
average composition of a crucible and therefore its price. A swap can improve
the total price without changing the inventory of pots.

## Choose a starting point

- [Install from PyPI](installation.md) and run the library on the bundled data.
- [Set up local development](development.md) to run the scripts, tests, and docs.
- [Follow the six-pot example](worked-example.md) to check a small problem by hand
  and enumerate its exact optimum.
- [Read the mathematical model](mathematics.md) for the pricing and constraints.
- [Compare the solvers](solvers.md) and [run the Solver Arena](arena.md).

## What a result means

A run reports its best score and why it stopped. A local optimum means no single
allowed swap improves the current arrangement beyond the numerical tolerance.
The full assignment's global optimum is not established by these searches.
The six-pot example is small enough to verify exhaustively.

The CSV files are bundled assignment inputs. Their original source and the
intended treatment of the lowest price row still need confirmation. The
mathematical model states the pricing rule used by this implementation.
