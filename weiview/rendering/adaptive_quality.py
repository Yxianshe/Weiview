"""Bounded, hysteretic screen sampling driven by render wall time."""
import math


class AdaptiveQuality:
    def __init__(self,target_ms=1000/30):
        self.target_ms=target_ms;self.active=False;self.scale=1.
        self.estimate=None;self.frames=0;self.seed=2.

    def begin(self):
        if self.active:return
        self.active=True;self.scale=self.seed;self.estimate=None;self.frames=0

    def end(self):
        if self.active:self.seed=min(3.,max(1.25,self.scale))
        self.active=False;self.scale=1.;self.estimate=None;self.frames=0

    def observe(self,milliseconds):
        if not self.active or not math.isfinite(milliseconds) or milliseconds<=0:return
        self.estimate=milliseconds if self.estimate is None else .75*self.estimate+.25*milliseconds
        self.frames+=1
        if self.frames<3:return
        self.frames=0
        ratio=self.estimate/self.target_ms
        if ratio>1.2:self.scale=min(4.,self.scale*min(1.25,math.sqrt(ratio)))
        elif ratio<.65:self.scale=max(1.,self.scale*.88)
