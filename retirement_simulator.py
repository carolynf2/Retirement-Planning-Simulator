import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

class WithdrawalStrategy(Enum):
    FIXED_AMOUNT = "fixed_amount"
    FIXED_PERCENTAGE = "fixed_percentage"
    DYNAMIC_PERCENTAGE = "dynamic_percentage"
    BUCKET_STRATEGY = "bucket_strategy"
    GLIDE_PATH = "glide_path"

class InvestmentProfile(Enum):
    CONSERVATIVE = "conservative"
    MODERATE = "moderate" 
    AGGRESSIVE = "aggressive"
    CUSTOM = "custom"

@dataclass
class AssetAllocation:
    stocks: float  # percentage
    bonds: float   # percentage
    cash: float    # percentage
    
    def __post_init__(self):
        total = self.stocks + self.bonds + self.cash
        if abs(total - 100) > 0.01:
            raise ValueError(f"Asset allocation must sum to 100%, got {total}%")

@dataclass
class RetirementGoals:
    target_retirement_age: int
    desired_annual_income: float
    life_expectancy: int
    inflation_rate: float
    tax_rate: float

@dataclass
class SavingsScenario:
    name: str
    current_age: int
    current_savings: float
    annual_contribution: float
    employer_match: float
    contribution_increases: float  # annual percentage increase
    asset_allocation: AssetAllocation
    investment_profile: InvestmentProfile

@dataclass
class MarketConditions:
    stock_mean_return: float
    stock_volatility: float
    bond_mean_return: float
    bond_volatility: float
    cash_return: float
    correlation: float  # correlation between stocks and bonds

@dataclass
class WithdrawalConfig:
    strategy: WithdrawalStrategy
    initial_amount: Optional[float] = None
    percentage: Optional[float] = None
    floor_amount: Optional[float] = None
    ceiling_amount: Optional[float] = None
    adjustment_frequency: int = 1  # years

@dataclass
class SimulationResult:
    scenario_name: str
    projection_years: List[int]
    portfolio_values: List[float]
    annual_contributions: List[float]
    annual_withdrawals: List[float]
    success_probability: float
    median_final_value: float
    percentile_10: float
    percentile_90: float
    years_money_lasts: int

class RetirementSimulator:
    def __init__(self):
        self.scenarios: List[SavingsScenario] = []
        self.market_conditions = MarketConditions(
            stock_mean_return=0.10,
            stock_volatility=0.16,
            bond_mean_return=0.04,
            bond_volatility=0.05,
            cash_return=0.02,
            correlation=-0.1
        )
        self.simulation_runs = 1000
        np.random.seed(42)
    
    def add_scenario(self, scenario: SavingsScenario):
        self.scenarios.append(scenario)
    
    def set_market_conditions(self, conditions: MarketConditions):
        self.market_conditions = conditions
    
    def generate_market_returns(self, years: int, num_simulations: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """Generate correlated stock and bond returns using Monte Carlo simulation"""
        
        # Create correlation matrix
        correlation_matrix = np.array([
            [1.0, self.market_conditions.correlation],
            [self.market_conditions.correlation, 1.0]
        ])
        
        # Generate correlated random variables
        random_vars = np.random.multivariate_normal(
            mean=[0, 0],
            cov=correlation_matrix,
            size=(num_simulations, years)
        )
        
        # Transform to returns
        stock_returns = (self.market_conditions.stock_mean_return + 
                        self.market_conditions.stock_volatility * random_vars[:, :, 0])
        
        bond_returns = (self.market_conditions.bond_mean_return + 
                       self.market_conditions.bond_volatility * random_vars[:, :, 1])
        
        return stock_returns, bond_returns
    
    def calculate_portfolio_return(self, stock_return: float, bond_return: float, 
                                 allocation: AssetAllocation) -> float:
        """Calculate portfolio return based on asset allocation"""
        return (allocation.stocks/100 * stock_return + 
                allocation.bonds/100 * bond_return + 
                allocation.cash/100 * self.market_conditions.cash_return)
    
    def apply_withdrawal_strategy(self, portfolio_value: float, year: int, 
                                withdrawal_config: WithdrawalConfig,
                                initial_portfolio: Optional[float]) -> float:
        """Apply withdrawal strategy and return withdrawal amount"""
        
        if withdrawal_config.strategy == WithdrawalStrategy.FIXED_AMOUNT:
            return min(withdrawal_config.initial_amount, portfolio_value * 0.95)
        
        elif withdrawal_config.strategy == WithdrawalStrategy.FIXED_PERCENTAGE:
            return portfolio_value * (withdrawal_config.percentage / 100)
        
        elif withdrawal_config.strategy == WithdrawalStrategy.DYNAMIC_PERCENTAGE:
            # Adjust percentage based on portfolio performance
            base_percentage = withdrawal_config.percentage / 100
            
            if initial_portfolio and initial_portfolio > 0:
                performance_factor = portfolio_value / initial_portfolio
                
                if performance_factor > 1.2:
                    adjusted_percentage = base_percentage * 1.1
                elif performance_factor < 0.8:
                    adjusted_percentage = base_percentage * 0.9
                else:
                    adjusted_percentage = base_percentage
            else:
                adjusted_percentage = base_percentage
            
            withdrawal = portfolio_value * adjusted_percentage
            
            # Apply floor and ceiling if specified
            if withdrawal_config.floor_amount:
                withdrawal = max(withdrawal, withdrawal_config.floor_amount)
            if withdrawal_config.ceiling_amount:
                withdrawal = min(withdrawal, withdrawal_config.ceiling_amount)
            
            return withdrawal
        
        elif withdrawal_config.strategy == WithdrawalStrategy.BUCKET_STRATEGY:
            # Simplified bucket strategy - withdraw 4% but adjust based on market conditions
            base_withdrawal = portfolio_value * 0.04
            if year <= 5:  # First 5 years, be more conservative
                return base_withdrawal * 0.9
            else:
                return base_withdrawal
        
        elif withdrawal_config.strategy == WithdrawalStrategy.GLIDE_PATH:
            # Decrease withdrawal rate over time
            initial_rate = withdrawal_config.percentage / 100
            age_factor = max(0.5, 1.0 - (year * 0.01))  # Gradually decrease
            return portfolio_value * initial_rate * age_factor
        
        return 0
    
    def simulate_retirement_scenario(self, scenario: SavingsScenario, 
                                   retirement_goals: RetirementGoals,
                                   withdrawal_config: WithdrawalConfig) -> SimulationResult:
        """Run Monte Carlo simulation for a retirement scenario"""
        
        working_years = retirement_goals.target_retirement_age - scenario.current_age
        retirement_years = retirement_goals.life_expectancy - retirement_goals.target_retirement_age
        total_years = working_years + retirement_years
        
        # Generate market returns for all simulations
        stock_returns, bond_returns = self.generate_market_returns(total_years, self.simulation_runs)
        
        # Storage for simulation results
        final_values = []
        money_lasts_years = []
        
        for sim in range(self.simulation_runs):
            portfolio_value = scenario.current_savings
            annual_contribution = scenario.annual_contribution
            initial_retirement_portfolio = None
            
            for year in range(total_years):
                # Calculate portfolio return
                portfolio_return = self.calculate_portfolio_return(
                    stock_returns[sim, year], 
                    bond_returns[sim, year], 
                    scenario.asset_allocation
                )
                
                # Apply investment growth
                portfolio_value *= (1 + portfolio_return)
                
                if year < working_years:
                    # Accumulation phase
                    total_contribution = annual_contribution + scenario.employer_match
                    portfolio_value += total_contribution
                    
                    # Increase contribution annually
                    annual_contribution *= (1 + scenario.contribution_increases / 100)
                else:
                    # Withdrawal phase
                    retirement_year = year - working_years
                    
                    # Set initial retirement portfolio value on first retirement year
                    if retirement_year == 0:
                        initial_retirement_portfolio = portfolio_value
                    
                    withdrawal = self.apply_withdrawal_strategy(
                        portfolio_value, retirement_year, withdrawal_config, 
                        initial_retirement_portfolio
                    )
                    
                    # Apply inflation to withdrawal
                    inflation_factor = (1 + retirement_goals.inflation_rate / 100) ** retirement_year
                    withdrawal *= inflation_factor
                    
                    # Apply taxes
                    withdrawal_after_tax = withdrawal * (1 + retirement_goals.tax_rate / 100)
                    
                    portfolio_value -= withdrawal_after_tax
                    
                    # Check if money runs out
                    if portfolio_value <= 0:
                        money_lasts_years.append(retirement_year)
                        break
            
            final_values.append(max(0, portfolio_value))
            if portfolio_value > 0:
                money_lasts_years.append(retirement_years)
        
        # Calculate statistics
        final_values = np.array(final_values)
        success_rate = np.sum(final_values > 0) / len(final_values)
        
        # Create single projection for visualization (median case)
        median_projection = self._create_median_projection(
            scenario, retirement_goals, withdrawal_config, total_years
        )
        
        return SimulationResult(
            scenario_name=scenario.name,
            projection_years=list(range(scenario.current_age, scenario.current_age + total_years)),
            portfolio_values=median_projection['portfolio_values'],
            annual_contributions=median_projection['contributions'],
            annual_withdrawals=median_projection['withdrawals'],
            success_probability=success_rate,
            median_final_value=np.median(final_values),
            percentile_10=np.percentile(final_values, 10),
            percentile_90=np.percentile(final_values, 90),
            years_money_lasts=int(np.median(money_lasts_years)) if money_lasts_years else retirement_years
        )
    
    def _create_median_projection(self, scenario: SavingsScenario, 
                                retirement_goals: RetirementGoals,
                                withdrawal_config: WithdrawalConfig,
                                total_years: int) -> Dict:
        """Create a single median projection for visualization"""
        
        working_years = retirement_goals.target_retirement_age - scenario.current_age
        portfolio_value = scenario.current_savings
        annual_contribution = scenario.annual_contribution
        initial_retirement_portfolio = None
        
        portfolio_values = [portfolio_value]
        contributions = []
        withdrawals = []
        
        for year in range(total_years):
            # Use expected returns instead of random
            expected_return = self.calculate_portfolio_return(
                self.market_conditions.stock_mean_return,
                self.market_conditions.bond_mean_return,
                scenario.asset_allocation
            )
            
            portfolio_value *= (1 + expected_return)
            
            if year < working_years:
                # Accumulation phase
                total_contribution = annual_contribution + scenario.employer_match
                portfolio_value += total_contribution
                contributions.append(total_contribution)
                withdrawals.append(0)
                
                annual_contribution *= (1 + scenario.contribution_increases / 100)
            else:
                # Withdrawal phase
                retirement_year = year - working_years
                
                # Set initial retirement portfolio value on first retirement year
                if retirement_year == 0:
                    initial_retirement_portfolio = portfolio_value
                
                withdrawal = self.apply_withdrawal_strategy(
                    portfolio_value, retirement_year, withdrawal_config, 
                    initial_retirement_portfolio
                )
                
                # Apply inflation
                inflation_factor = (1 + retirement_goals.inflation_rate / 100) ** retirement_year
                withdrawal *= inflation_factor
                
                # Apply taxes
                withdrawal_after_tax = withdrawal * (1 + retirement_goals.tax_rate / 100)
                
                portfolio_value -= withdrawal_after_tax
                contributions.append(0)
                withdrawals.append(withdrawal_after_tax)
            
            portfolio_values.append(max(0, portfolio_value))
        
        return {
            'portfolio_values': portfolio_values,
            'contributions': contributions,
            'withdrawals': withdrawals
        }
    
    def compare_scenarios(self, scenarios: List[SavingsScenario], 
                         retirement_goals: RetirementGoals,
                         withdrawal_config: WithdrawalConfig) -> List[SimulationResult]:
        """Compare multiple retirement scenarios"""
        
        results = []
        for scenario in scenarios:
            result = self.simulate_retirement_scenario(scenario, retirement_goals, withdrawal_config)
            results.append(result)
        
        return results
    
    def analyze_withdrawal_strategies(self, scenario: SavingsScenario,
                                    retirement_goals: RetirementGoals) -> Dict[str, SimulationResult]:
        """Compare different withdrawal strategies"""
        
        strategies = {
            "4% Rule": WithdrawalConfig(
                strategy=WithdrawalStrategy.FIXED_PERCENTAGE,
                percentage=4.0
            ),
            "Dynamic 4%": WithdrawalConfig(
                strategy=WithdrawalStrategy.DYNAMIC_PERCENTAGE,
                percentage=4.0,
                floor_amount=retirement_goals.desired_annual_income * 0.8,
                ceiling_amount=retirement_goals.desired_annual_income * 1.2
            ),
            "Bucket Strategy": WithdrawalConfig(
                strategy=WithdrawalStrategy.BUCKET_STRATEGY,
                percentage=4.0
            ),
            "Glide Path": WithdrawalConfig(
                strategy=WithdrawalStrategy.GLIDE_PATH,
                percentage=4.5
            )
        }
        
        results = {}
        for name, config in strategies.items():
            result = self.simulate_retirement_scenario(scenario, retirement_goals, config)
            results[name] = result
        
        return results

def create_sample_scenarios() -> Tuple[List[SavingsScenario], RetirementGoals, WithdrawalConfig]:
    """Create comprehensive sample retirement scenarios"""
    
    # Define asset allocations
    conservative = AssetAllocation(stocks=30, bonds=60, cash=10)
    moderate = AssetAllocation(stocks=60, bonds=35, cash=5)
    aggressive = AssetAllocation(stocks=80, bonds=18, cash=2)
    
    # Sample scenarios
    scenarios = [
        SavingsScenario(
            name="Conservative Saver",
            current_age=25,
            current_savings=5000,
            annual_contribution=6000,
            employer_match=3000,
            contribution_increases=3.0,
            asset_allocation=moderate,
            investment_profile=InvestmentProfile.MODERATE
        ),
        SavingsScenario(
            name="Aggressive Young Professional",
            current_age=30,
            current_savings=25000,
            annual_contribution=15000,
            employer_match=7500,
            contribution_increases=4.0,
            asset_allocation=aggressive,
            investment_profile=InvestmentProfile.AGGRESSIVE
        ),
        SavingsScenario(
            name="Late Starter",
            current_age=45,
            current_savings=50000,
            annual_contribution=25000,
            employer_match=10000,
            contribution_increases=5.0,
            asset_allocation=moderate,
            investment_profile=InvestmentProfile.MODERATE
        ),
        SavingsScenario(
            name="High Earner",
            current_age=35,
            current_savings=100000,
            annual_contribution=50000,
            employer_match=15000,
            contribution_increases=3.5,
            asset_allocation=aggressive,
            investment_profile=InvestmentProfile.AGGRESSIVE
        ),
        SavingsScenario(
            name="Conservative Approach",
            current_age=40,
            current_savings=75000,
            annual_contribution=12000,
            employer_match=6000,
            contribution_increases=2.5,
            asset_allocation=conservative,
            investment_profile=InvestmentProfile.CONSERVATIVE
        )
    ]
    
    # Retirement goals
    retirement_goals = RetirementGoals(
        target_retirement_age=65,
        desired_annual_income=80000,
        life_expectancy=90,
        inflation_rate=2.5,
        tax_rate=0.15
    )
    
    # Default withdrawal strategy
    withdrawal_config = WithdrawalConfig(
        strategy=WithdrawalStrategy.DYNAMIC_PERCENTAGE,
        percentage=4.0,
        floor_amount=60000,
        ceiling_amount=120000
    )
    
    return scenarios, retirement_goals, withdrawal_config

def create_visualizations(results: List[SimulationResult], 
                         retirement_goals: RetirementGoals):
    """Create comprehensive retirement planning visualizations"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Portfolio Growth Projections
    for result in results:
        ages = result.projection_years
        values = [v/1000 for v in result.portfolio_values]  # Convert to thousands
        
        # Ensure ages and values have same length
        min_length = min(len(ages), len(values))
        ages = ages[:min_length]
        values = values[:min_length]
        
        axes[0, 0].plot(ages, values, linewidth=2, label=result.scenario_name, marker='o', markersize=3)
    
    axes[0, 0].axvline(x=retirement_goals.target_retirement_age, color='red', 
                      linestyle='--', alpha=0.7, label='Retirement Age')
    axes[0, 0].set_title('Portfolio Value Projections')
    axes[0, 0].set_xlabel('Age')
    axes[0, 0].set_ylabel('Portfolio Value ($000s)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Success Probability Comparison
    scenario_names = [result.scenario_name for result in results]
    success_rates = [result.success_probability * 100 for result in results]
    
    bars = axes[0, 1].bar(range(len(scenario_names)), success_rates, 
                         color=['green' if rate >= 90 else 'orange' if rate >= 75 else 'red' 
                               for rate in success_rates], alpha=0.7)
    axes[0, 1].set_title('Retirement Success Probability')
    axes[0, 1].set_ylabel('Success Rate (%)')
    axes[0, 1].set_xticks(range(len(scenario_names)))
    axes[0, 1].set_xticklabels([name[:15] for name in scenario_names], rotation=45)
    axes[0, 1].axhline(y=90, color='green', linestyle='--', alpha=0.5, label='Target: 90%')
    axes[0, 1].set_ylim(0, 100)
    
    # Add percentage labels on bars
    for bar, rate in zip(bars, success_rates):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                       f'{rate:.1f}%', ha='center', va='bottom', fontsize=9)
    
    axes[0, 1].legend()
    
    # Final Portfolio Values (Box Plot)
    final_values_data = []
    labels = []
    for result in results:
        # Create some sample data around the median for box plot
        median = result.median_final_value
        p10 = result.percentile_10
        p90 = result.percentile_90
        
        # Generate sample data for box plot
        sample_data = np.random.normal(median, (p90-p10)/4, 100)
        sample_data = np.clip(sample_data, p10, p90)
        
        final_values_data.append(sample_data / 1000)  # Convert to thousands
        labels.append(result.scenario_name[:15])
    
    axes[1, 0].boxplot(final_values_data, labels=labels)
    axes[1, 0].set_title('Final Portfolio Value Distribution')
    axes[1, 0].set_ylabel('Portfolio Value ($000s)')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Contribution vs Withdrawal Timeline (sample scenario)
    if results:
        sample_result = results[0]  # Use first scenario for timeline
        ages = sample_result.projection_years[:-1]  # Exclude last year
        contributions = [c/1000 for c in sample_result.annual_contributions]
        withdrawals = [-w/1000 for w in sample_result.annual_withdrawals]  # Negative for withdrawals
        
        # Find retirement age index
        retirement_idx = None
        for i, age in enumerate(ages):
            if age >= retirement_goals.target_retirement_age:
                retirement_idx = i
                break
        
        if retirement_idx:
            # Ensure data lengths match
            contrib_ages = ages[:retirement_idx]
            contrib_values = contributions[:retirement_idx]
            min_contrib_len = min(len(contrib_ages), len(contrib_values))
            
            withdrawal_ages = ages[retirement_idx:]
            withdrawal_values = withdrawals[retirement_idx:]
            min_withdrawal_len = min(len(withdrawal_ages), len(withdrawal_values))
            
            # Plot contributions (positive)
            if min_contrib_len > 0:
                axes[1, 1].bar(contrib_ages[:min_contrib_len], contrib_values[:min_contrib_len], 
                              color='green', alpha=0.7, label='Contributions')
            
            # Plot withdrawals (negative)
            if min_withdrawal_len > 0:
                axes[1, 1].bar(withdrawal_ages[:min_withdrawal_len], withdrawal_values[:min_withdrawal_len], 
                              color='red', alpha=0.7, label='Withdrawals')
        
        axes[1, 1].axvline(x=retirement_goals.target_retirement_age, color='black', 
                          linestyle='--', alpha=0.7, label='Retirement')
        axes[1, 1].set_title(f'Cash Flow Timeline - {sample_result.scenario_name}')
        axes[1, 1].set_xlabel('Age')
        axes[1, 1].set_ylabel('Annual Amount ($000s)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('retirement_planning_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_strategy_comparison_visualization(strategy_results: Dict[str, SimulationResult]):
    """Create visualization comparing withdrawal strategies"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Success rates comparison
    strategies = list(strategy_results.keys())
    success_rates = [result.success_probability * 100 for result in strategy_results.values()]
    
    bars = axes[0].bar(strategies, success_rates, 
                      color=['darkgreen', 'lightgreen', 'orange', 'blue'], alpha=0.7)
    axes[0].set_title('Withdrawal Strategy Success Rates')
    axes[0].set_ylabel('Success Probability (%)')
    axes[0].set_ylim(0, 100)
    axes[0].tick_params(axis='x', rotation=45)
    
    for bar, rate in zip(bars, success_rates):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                    f'{rate:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # Final values comparison
    final_values = [result.median_final_value / 1000 for result in strategy_results.values()]
    
    bars = axes[1].bar(strategies, final_values, 
                      color=['darkgreen', 'lightgreen', 'orange', 'blue'], alpha=0.7)
    axes[1].set_title('Median Final Portfolio Value')
    axes[1].set_ylabel('Portfolio Value ($000s)')
    axes[1].tick_params(axis='x', rotation=45)
    
    for bar, value in zip(bars, final_values):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(final_values)*0.01, 
                    f'${value:.0f}K', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('withdrawal_strategy_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    print("=== Retirement Planning Simulator ===\n")
    
    # Create simulator
    simulator = RetirementSimulator()
    
    print("Loading sample retirement scenarios...")
    scenarios, retirement_goals, withdrawal_config = create_sample_scenarios()
    
    print(f"Analyzing {len(scenarios)} retirement scenarios...")
    print(f"Target retirement age: {retirement_goals.target_retirement_age}")
    print(f"Desired annual income: ${retirement_goals.desired_annual_income:,.0f}")
    print(f"Life expectancy: {retirement_goals.life_expectancy}")
    print(f"Running {simulator.simulation_runs} Monte Carlo simulations per scenario...\n")
    
    # Run scenario comparisons
    results = simulator.compare_scenarios(scenarios, retirement_goals, withdrawal_config)
    
    print("1. Retirement Scenario Analysis:")
    for result in results:
        print(f"\n{result.scenario_name}:")
        print(f"  Success Probability: {result.success_probability*100:.1f}%")
        print(f"  Median Final Value: ${result.median_final_value:,.0f}")
        print(f"  Money Lasts: {result.years_money_lasts} years in retirement")
        print(f"  10th Percentile: ${result.percentile_10:,.0f}")
        print(f"  90th Percentile: ${result.percentile_90:,.0f}")
    
    # Find best and worst scenarios
    best_scenario = max(results, key=lambda x: x.success_probability)
    worst_scenario = min(results, key=lambda x: x.success_probability)
    
    print(f"\n2. Scenario Rankings:")
    print(f"Best Success Rate: {best_scenario.scenario_name} ({best_scenario.success_probability*100:.1f}%)")
    print(f"Lowest Success Rate: {worst_scenario.scenario_name} ({worst_scenario.success_probability*100:.1f}%)")
    
    # Analyze different withdrawal strategies using the best scenario
    print(f"\n3. Withdrawal Strategy Analysis (using {best_scenario.scenario_name}):")
    
    # Find the original scenario object
    best_scenario_obj = next(s for s in scenarios if s.name == best_scenario.scenario_name)
    strategy_results = simulator.analyze_withdrawal_strategies(best_scenario_obj, retirement_goals)
    
    for strategy_name, result in strategy_results.items():
        print(f"\n{strategy_name}:")
        print(f"  Success Probability: {result.success_probability*100:.1f}%")
        print(f"  Median Final Value: ${result.median_final_value:,.0f}")
        print(f"  Money Lasts: {result.years_money_lasts} years")
    
    # Find best withdrawal strategy
    best_strategy = max(strategy_results.items(), key=lambda x: x[1].success_probability)
    print(f"\nBest Withdrawal Strategy: {best_strategy[0]} ({best_strategy[1].success_probability*100:.1f}% success)")
    
    print(f"\n4. Key Insights:")
    
    # Portfolio value insights
    highest_final_value = max(results, key=lambda x: x.median_final_value)
    print(f"+ Highest projected wealth: {highest_final_value.scenario_name} (${highest_final_value.median_final_value:,.0f})")
    
    # Risk insights
    safest_scenario = max(results, key=lambda x: x.percentile_10)
    print(f"+ Most reliable scenario: {safest_scenario.scenario_name} (${safest_scenario.percentile_10:,.0f} worst case)")
    
    # Success rate insights
    successful_scenarios = [r for r in results if r.success_probability >= 0.9]
    print(f"+ {len(successful_scenarios)} out of {len(results)} scenarios have 90%+ success probability")
    
    # Risk warnings
    risky_scenarios = [r for r in results if r.success_probability < 0.75]
    if risky_scenarios:
        print(f"! {len(risky_scenarios)} scenarios have concerning success rates (<75%)")
        for scenario in risky_scenarios:
            print(f"  - {scenario.scenario_name}: {scenario.success_probability*100:.1f}%")
    
    print(f"\n5. Recommendations:")
    
    # Age-based recommendations
    young_scenarios = [s for s in scenarios if s.current_age <= 35]
    if young_scenarios:
        print("+ Young savers should consider aggressive asset allocation for long-term growth")
    
    # Contribution recommendations
    low_contrib_scenarios = [s for s in scenarios if s.annual_contribution < 15000]
    if low_contrib_scenarios:
        print("+ Consider increasing contributions to maximize employer match and tax benefits")
    
    # Asset allocation recommendations
    conservative_scenarios = [s for s in scenarios if s.asset_allocation.stocks < 50]
    if conservative_scenarios:
        print("+ Conservative allocations may need higher contribution rates to meet goals")
    
    print(f"\n6. Generating visualizations...")
    create_visualizations(results, retirement_goals)
    print("Retirement scenario analysis saved as 'retirement_planning_analysis.png'")
    
    create_strategy_comparison_visualization(strategy_results)
    print("Withdrawal strategy comparison saved as 'withdrawal_strategy_comparison.png'")
    
    print(f"\nRetirement planning simulation completed!")

if __name__ == "__main__":
    main()