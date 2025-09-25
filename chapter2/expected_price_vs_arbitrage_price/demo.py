#! /usr/bin/env python3
# vim: expandtab shiftwidth=4 tabstop=4

"""This is meant to demonstrate the difference between p (an _opinion_ of the probability of an upward stock motion)
   and q (the value "p" _must_ be in order to prevent arbitrage.)"""

import math
import random
from typing import Any, Optional, Tuple
from abc import ABC, abstractmethod

class BabyBase(ABC):
    #pylint: disable=too-many-arguments,too-many-positional-arguments,invalid-name
    def __init__(self, *, s1_curr: float, s2_down: float,  s3_up: float, probability_up: float, bond_price: float, risk_free_rate_yearly: float, dt: float):
        self._s1_curr = s1_curr
        self._s2_down = s2_down
        self._s3_up = s3_up
        self._probability_up = probability_up
        self._bond_price = bond_price
        self._risk_free_rate_yearly = risk_free_rate_yearly
        self._dt = dt
    #pylint: enable=too-many-arguments,too-many-positional-arguments,invalid-name

    @property
    @abstractmethod
    def type(self) -> str: ...

    #pylint: disable=invalid-name
    @property
    def dt(self) -> float:
        return self._dt
    #pylint: enable=invalid-name

    @property
    def risk_free_rate_yearly(self) -> float:
        return self._risk_free_rate_yearly

    @property
    def exprdt(self) -> float:
        return math.exp(self.risk_free_rate_yearly * self.dt)

    @property
    def bond_price(self) -> float:
        return self._bond_price

    @property
    def curr(self) -> float:
        return self._s1_curr

    #pylint: disable=invalid-name
    @property
    def up(self) -> float:
        return self._s3_up
    #pylint: enable=invalid-name

    @property
    def down(self) -> float:
        return self._s2_down

    @abstractmethod
    def payoff(self, val: float) -> float: ...

    @property
    def expected_price(self) -> float:
        return self._probability_up * self.payoff(self.up) + (1.0 - self._probability_up) * self.payoff(self.down)

    @property
    def arbitrage_probability(self) -> float:
        return (self.curr * self.exprdt - self.down) / (self.up - self.down)

    @property
    def arbitrage_price(self) -> float:
        return (self.arbitrage_probability * self.payoff(self.up) + (1.0 - self.arbitrage_probability) * self.payoff(self.down)) / self.exprdt

    @property
    def phi_stock_percent(self) -> float:
        # In the book (page 14, third equation down) this looks like
        #     \phi = \frac{(f(3_-f(2))}{s_3-s_2}
        return (self.payoff(self.up) - self.payoff(self.down)) / (self.up - self.down)

    @property
    def psi_bond_percent(self) -> float:
        # In the book (page 14, fourth equation down) this looks like
        #     \psi = B_0^{-1}exp(-r \delta t)f(3) - \frac{(f(3)-f(2))s_3}{s_3-s_2}
        #     \psi = B_0^{-1}exp(-r \delta t)\left(f(3) - \frac{(f(3)-f(2))s_3}{s_3-s_2}\right)\\
        #     \psi = B_0^{-1}exp(-r \delta t)\left(f(3) - s_3 \cdot \frac{(f(3)-f(2))}{s_3-s_2}\right) \\

        # But, \frac{(f(3_-f(2))}{s_3-s_2} == \phi
        # So, we can re-write this as
        #     \psi = B_0^{-1}exp(-r \delta t)(f(3) - s_3 \cdot \phi)
        #     \psi = \frac{f(3) - s_3 \cdot \phi}{B_0 exp(r \delta t)}
        return (self.payoff(self.up) - self.up * self.phi_stock_percent) / (self.bond_price * self.exprdt)

    def compute_outcome(self, outcome: Optional[int]=None) -> Tuple[int, float]:
        outcome = outcome or (1 if random.random() < self._probability_up else 0)
        if outcome == 1:
            # Up movement
            return outcome, self.payoff(self.up)
        if outcome == 0:
            # Down movement
            return outcome, self.payoff(self.down)
        raise ValueError(f"outcome must be either 0 or 1, instead found {outcome=:d}")

class BabyForward(BabyBase):
    def __init__(self, *, strike_price: float, **kwargs: Any):
        super().__init__(**kwargs)
        # strike_price is "k" in the book (and most finance literature)
        self._strike_price = strike_price

    @property
    def type(self) -> str:
        return "Forward"

    def payoff(self, val: float) -> float:
        return val - self._strike_price

class Portfolio:
    def __init__(self, *, quote: BabyBase, stock_amount: float, bond_amount: float, option_amount: float):
        self._quote = quote
        self._stock_amount = stock_amount
        self._bond_amount = bond_amount
        self._option_amount = option_amount

    def entry_price(self) -> float:
        return (
            self._stock_amount * self._quote.curr
            + self._bond_amount * self._quote.bond_price
            + self._option_amount * self._quote.expected_price
        )

    def exit_price(self, outcome: Optional[int]=None) -> float:
        outcome, payout = self._quote.compute_outcome(outcome=outcome)
        if outcome == 1:
            stock_final = self._quote.up
        elif outcome == 0:
            stock_final = self._quote.down
        else:
            raise ValueError(f"outcome must be either 0 or 1, instead found {outcome=:d}")

        return (
            self._stock_amount * stock_final
            + self._bond_amount * self._quote.bond_price * self._quote.exprdt
            + self._option_amount * payout
        )

    def report(self) -> None:
        # The bond value is the same whether up or down.
        bond_value_t0 = self._bond_amount * self._quote.bond_price
        bond_value_t1 = self._bond_amount * self._quote.bond_price * self._quote.exprdt
        option_value_0 = self._option_amount * self._quote.expected_price
        option_value_up = self._option_amount * self._quote.payoff(self._quote.up)
        option_value_down = self._option_amount * self._quote.payoff(self._quote.down)

        print("# Up movement.")
        print( "|type |amount|price@t=0|value@t=0|price@t=dt|value@t=dt|")
        print( "|-----|-----:|--------:|--------:|---------:|---------:|")
        print(f"|Stock|{self._stock_amount:.7f}|${self._quote.curr:.4f}|${self._stock_amount*self._quote.curr:.4f}|${self._quote.up:.4f}|${self._stock_amount*self._quote.up:.4f}|")

        print(f"|Bond|{self._bond_amount:.7f}|${self._quote.bond_price:.4f}|${bond_value_t0:.4f}|${self._quote.bond_price * self._quote.exprdt:.4f}|${bond_value_t1:.4f}|")
        print(f"|{self._quote.type:s}|{self._option_amount:.7f}|${self._quote.expected_price:.4f}|${option_value_0:.4f}|${self._quote.payoff(self._quote.up):.4f}|${option_value_up:.4f}|")
        print( "|-----|-----:|--------:|--------:|---------:|---------:|")

        print(f"|Total|||${self.entry_price():.4f}||${self.exit_price(1):.4f}|")
        print()
        print("# Down movement.")
        print( "|type |amount|price@t=0|value@t=0|price@t=dt|value@t=dt|")
        print( "|-----|-----:|--------:|--------:|---------:|---------:|")
        print(f"|Stock|{self._stock_amount:.7f}|${self._quote.curr:.4f}|${self._stock_amount*self._quote.curr:.4f}|${self._quote.down:.4f}|${self._stock_amount*self._quote.down:.4f}|")
        print(f"|Bond|{self._bond_amount:.7f}|${self._quote.bond_price:.4f}|${bond_value_t0:.4f}|${self._quote.bond_price * self._quote.exprdt:.4f}|${bond_value_t1:.4f}|")
        print(f"|{self._quote.type:s}|{self._option_amount:.7f}|${self._quote.expected_price:.4f}|${option_value_0:.4f}|${self._quote.payoff(self._quote.down):.4f}|${option_value_down:.4f}|")
        print( "|-----|-----:|--------:|--------:|---------:|---------:|")

        print(f"|Total|||${self.entry_price():.4f}||${self.exit_price(0):.4f}|")
        print()

def main() -> None:
    option = BabyForward(
        bond_price=50.0,
        strike_price=100.0,
        s1_curr=100.0,
        s2_down=90,
        s3_up=110,
        probability_up=0.999,
        risk_free_rate_yearly=math.log(1.07),
        dt=1/52 # dt is one week.
    )
    expected_price = option.expected_price
    arbitrage_price = option.arbitrage_price
    print(f"{expected_price=:.7f}, {arbitrage_price=:.7f}")
    print(f"{option.arbitrage_probability:.7f}")
    print(option.compute_outcome())

    # The market has priced the option (stupidly) at the expected price.
    # Depending on which is more expensive, we will _buy_ the cheap one and sell the expensive one.
    portfolio: Optional[Portfolio] = None
    if expected_price > arbitrage_price:
        # buy the replicating strategy
        # sell the option.
        # So, our portfolio, is long \phi stock, long \psi bond and short option.
        portfolio = Portfolio(
            quote=option,
            stock_amount=option.phi_stock_percent,
            bond_amount=option.psi_bond_percent,
            option_amount=-1
        )
    else:
        # sell the replicating strategy
        # buy the option.
        # So, our portfolio, is short \phi stock, short \psi bond and buy option.
        portfolio = Portfolio(
            quote=option,
            stock_amount=-option.phi_stock_percent,
            bond_amount=-option.psi_bond_percent,
            option_amount=1
        )

    assert portfolio is not None
    portfolio.report()

if __name__ == "__main__":
    main()
