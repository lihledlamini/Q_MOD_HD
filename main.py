from config.settings import Config
from data.loader import load_dataset
from qubo.indexing import build_variable_index
from domain.energy_model import EnergyModel
from hamiltonian.converter import qubo_to_ising
from execution.device import get_ibm_device
from qaoa.circuit import QAOAEngine
from execution.runner import QuantumRunner
from decoding.interpreter import SolutionInterpreter

def main():

    config = Config()

    dataset = load_dataset()

    index, rev, n = build_variable_index(
        dataset["nodes"],
        dataset["edges"],
        dataset["bits"]
    )

    Q = EnergyModel(dataset, index, dataset["bits"], config).build()

    H = qubo_to_ising(Q)

    dev = get_ibm_device(
        n,
        backend=config.BACKEND,
        shots=config.SHOTS
    )

    engine = QAOAEngine(H, dev, config.P)
    qnode = engine.build()

    runner = QuantumRunner(
        qnode,
        engine.h,
        engine.J,
        engine.const,
        engine.n,
        config
    )

    result = runner.run()

    interpreter = SolutionInterpreter(rev)
    decoded = interpreter.decode(result["bitstring"])

    print(result)
    print(decoded)


if __name__ == "__main__":
    main()
